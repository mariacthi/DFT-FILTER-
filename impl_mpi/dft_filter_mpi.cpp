#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_WRITE_IMPLEMENTATION

#include "../stb_image.h"
#include "../stb_image_write.h"
// https://github.com/nothings/stb
// biblioteca de read/write imagini fara optimizari

#include <bits/stdc++.h>
#include <complex>
#include <mpi.h>

#define THRESHOLD_FACTOR 0.001

using namespace std;

const double PI = M_PI;

// rank global pentru mesaje
int WORLD_RANK = 0;
int WORLD_SIZE = 1;

vector<complex<double>> dft_1d(const vector<complex<double>> &signal)
{
    int N = signal.size();
    vector<complex<double>> result(N, 0);
    for (int k = 0; k < N; ++k)
    {
        for (int n = 0; n < N; ++n)
        {
            double angle = 2.0 * PI * k * n / N;
            complex<double> expo(cos(angle), -sin(angle));
            result[k] += signal[n] * expo;
        }
    }
    return result;
}

vector<complex<double>> idft_1d(const vector<complex<double>> &signal)
{
    int N = signal.size();
    vector<complex<double>> result(N, 0);
    for (int k = 0; k < N; ++k)
    {
        for (int n = 0; n < N; ++n)
        {
            double angle = 2.0 * PI * k * n / N;
            complex<double> expo(cos(angle), sin(angle));
            result[k] += signal[n] * expo;
        }
        result[k] /= N;
    }
    return result;
}

vector<vector<complex<double>>> dft_2d(const vector<vector<complex<double>>> &image)
{
    int rows = image.size();
    int cols = image[0].size();

    vector<vector<complex<double>>> temp(rows, vector<complex<double>>(cols));
    for (int i = 0; i < rows; ++i)
    {
        temp[i] = dft_1d(image[i]);
    }

    vector<vector<complex<double>>> result(rows, vector<complex<double>>(cols));
    for (int j = 0; j < cols; ++j)
    {
        vector<complex<double>> column(rows);
        for (int i = 0; i < rows; ++i)
        {
            column[i] = temp[i][j];
        }
        vector<complex<double>> transformed_col = dft_1d(column);
        for (int i = 0; i < rows; ++i)
        {
            result[i][j] = transformed_col[i];
        }
    }

    return result;
}

vector<vector<complex<double>>> idft_2d(const vector<vector<complex<double>>> &freq)
{
    int rows = freq.size();
    int cols = freq[0].size();

    vector<vector<complex<double>>> temp(rows, vector<complex<double>>(cols));
    for (int i = 0; i < rows; ++i)
    {
        temp[i] = idft_1d(freq[i]);
    }

    vector<vector<complex<double>>> result(rows, vector<complex<double>>(cols));
    for (int j = 0; j < cols; ++j)
    {
        vector<complex<double>> column(rows);
        for (int i = 0; i < rows; ++i)
        {
            column[i] = temp[i][j];
        }
        vector<complex<double>> transformed_col = idft_1d(column);
        for (int i = 0; i < rows; ++i)
        {
            result[i][j] = transformed_col[i];
        }
    }

    return result;
}

void compress_channel_fft(const vector<vector<double>> &channel,
                          vector<vector<double>> &output,
                          int width, int height)
{
    output.resize(height, vector<double>(width, 0));

    vector<vector<complex<double>>> complex_channel(height, vector<complex<double>>(width));
    for (int i = 0; i < height; ++i)
    {
        for (int j = 0; j < width; ++j)
        {
            complex_channel[i][j] = complex<double>(channel[i][j], 0);
        }
    }

    vector<vector<complex<double>>> freq_domain = dft_2d(complex_channel);

    double max_magnitude = 0.0;
    for (int i = 0; i < height; ++i)
    {
        for (int j = 0; j < width; ++j)
        {
            double mag = abs(freq_domain[i][j]);
            if (mag > max_magnitude)
            {
                max_magnitude = mag;
            }
        }
    }

    double threshold = max_magnitude * THRESHOLD_FACTOR;

    int coeffs_kept = 0;
    for (int i = 0; i < height; ++i)
    {
        for (int j = 0; j < width; ++j)
        {
            if (abs(freq_domain[i][j]) < threshold)
            {
                freq_domain[i][j] = complex<double>(0, 0);
            }
            else
            {
                coeffs_kept++;
            }
        }
    }

    cout << "[Rank " << WORLD_RANK << "]  Max magnitude: " << max_magnitude
         << ", Threshold: " << threshold << endl;
    cout << "[Rank " << WORLD_RANK << "]  Coefficients kept: " << coeffs_kept
         << "/" << (width * height) << " ("
         << (100.0 * coeffs_kept / (width * height)) << "%)" << endl;

    vector<vector<complex<double>>> reconstructed = idft_2d(freq_domain);

    for (int i = 0; i < height; ++i)
    {
        for (int j = 0; j < width; ++j)
        {
            output[i][j] = reconstructed[i][j].real();
        }
    }
}

// helper ca să trecem din flat (1D) în 2D
void flat_to_2d(const vector<double> &flat,
                vector<vector<double>> &mat,
                int width, int height)
{
    mat.assign(height, vector<double>(width));
    for (int y = 0; y < height; ++y)
    {
        for (int x = 0; x < width; ++x)
        {
            mat[y][x] = flat[y * width + x];
        }
    }
}

// helper ca să trecem din 2D în flat (1D)
void to_flat(const vector<vector<double>> &mat,
             vector<double> &flat,
             int width, int height)
{
    flat.assign(width * height, 0.0);
    for (int y = 0; y < height; ++y)
    {
        for (int x = 0; x < width; ++x)
        {
            flat[y * width + x] = mat[y][x];
        }
    }
}

int main(int argc, char *argv[])
{
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &WORLD_RANK);
    MPI_Comm_size(MPI_COMM_WORLD, &WORLD_SIZE);

    string input_file;
    string output_file = "mpi_filtered_dft.jpg";
    string output_original = "mpi_original_copy.jpg";

    int width = 0, height = 0, channels = 0;
    vector<double> R_flat, G_flat, B_flat;

    if (WORLD_RANK == 0)
    {
        if (argc != 2)
        {
            cerr << "Usage: " << argv[0] << " <input_image>" << endl;
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        input_file = argv[1];

        unsigned char *img = stbi_load(input_file.c_str(), &width, &height, &channels, 0);
        if (!img)
        {
            cerr << "Image can't be read: " << input_file << endl;
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        cout << "Image successfully loaded " << width << "x" << height
             << ", Nr channels: " << channels << endl;

        if (!stbi_write_jpg(output_original.c_str(), width, height, channels, img, 90))
        {
            cerr << "Error writing copy image" << endl;
            stbi_image_free(img);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        int num_pixels = width * height;
        R_flat.assign(num_pixels, 0.0);
        G_flat.assign(num_pixels, 0.0);
        B_flat.assign(num_pixels, 0.0);

        for (int y = 0; y < height; ++y)
        {
            for (int x = 0; x < width; ++x)
            {
                int idx_img = (y * width + x) * channels;
                int idx = y * width + x;

                R_flat[idx] = img[idx_img];
                if (channels > 1)
                    G_flat[idx] = img[idx_img + 1];
                else
                    G_flat[idx] = R_flat[idx];

                if (channels > 2)
                    B_flat[idx] = img[idx_img + 2];
                else
                    B_flat[idx] = R_flat[idx];
            }
        }

        stbi_image_free(img);
    }

    // Broadcast dimensiuni și număr de canale
    MPI_Bcast(&width, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&height, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&channels, 1, MPI_INT, 0, MPI_COMM_WORLD);

    if (width == 0 || height == 0 || channels == 0)
    {
        MPI_Finalize();
        return 1;
    }

    int num_pixels = width * height;

    // Alte procese își alocă bufferele de intrare
    if (WORLD_RANK != 0)
    {
        R_flat.assign(num_pixels, 0.0);
        G_flat.assign(num_pixels, 0.0);
        B_flat.assign(num_pixels, 0.0);
    }

    // Trimitem datele de intrare tuturor
    MPI_Bcast(R_flat.data(), num_pixels, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    if (channels > 1)
        MPI_Bcast(G_flat.data(), num_pixels, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    if (channels > 2)
        MPI_Bcast(B_flat.data(), num_pixels, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    // Buffere de ieșire pe master
    vector<double> R_out_flat, G_out_flat, B_out_flat;
    if (WORLD_RANK == 0)
    {
        R_out_flat.assign(num_pixels, 0.0);
        if (channels > 1) G_out_flat.assign(num_pixels, 0.0);
        if (channels > 2) B_out_flat.assign(num_pixels, 0.0);
    }

    // fiecare proces (rank < channels) procesează un canal
    // canal 0 -> R, 1 -> G, 2 -> B
    int used_procs = min(WORLD_SIZE, channels);
    vector<double> local_out; // buffer de ieșire local, trimis la rank 0

    auto process_one_channel = [&](int channel_index,
                                   const vector<double> &in_flat,
                                   vector<double> &out_flat)
    {
        vector<vector<double>> ch2D, ch_comp;
        flat_to_2d(in_flat, ch2D, width, height);

        string name;
        if (channel_index == 0) name = "Red";
        else if (channel_index == 1) name = "Green";
        else name = "Blue";

        cout << "[Rank " << WORLD_RANK << "] Processing " << name << " channel..." << endl;
        compress_channel_fft(ch2D, ch_comp, width, height);
        to_flat(ch_comp, out_flat, width, height);
    };

    // procesele care au rank < used_procs se ocupă de canalele 0,1,2 (în limita channels)
    if (WORLD_RANK < used_procs)
    {
        int c = WORLD_RANK; // canalul asociat acestui rank
        const vector<double> *in_flat_ptr = nullptr;

        if (c == 0)
            in_flat_ptr = &R_flat;
        else if (c == 1)
            in_flat_ptr = &G_flat;
        else if (c == 2)
            in_flat_ptr = &B_flat;

        if (in_flat_ptr != nullptr)
        {
            process_one_channel(c, *in_flat_ptr, local_out);

            if (WORLD_RANK == 0)
            {
                // master își pune rezultatul direct în bufferul corect
                if (c == 0) R_out_flat = local_out;
                else if (c == 1 && channels > 1) G_out_flat = local_out;
                else if (c == 2 && channels > 2) B_out_flat = local_out;

                // cazul special: WORLD_SIZE == 2, channels == 3
                // rank 0 mai proceseaza si canalul 2 (B)
                if (WORLD_SIZE == 2 && channels == 3)
                {
                    process_one_channel(2, B_flat, local_out);
                    B_out_flat = local_out;
                }
            }
            else
            {
                // trimitem rezultatul la master, tag = indexul canalului
                MPI_Send(local_out.data(), num_pixels, MPI_DOUBLE,
                         0, c, MPI_COMM_WORLD);
            }
        }
    }

    // master strânge rezultatele
    if (WORLD_RANK == 0)
    {
        for (int c = 0; c < channels; ++c)
        {
            // canalul 0 este deja făcut local
            if (c == 0) continue;

            // cazul special 2 procese, 3 canale: canalul 2 a fost calculat tot local
            if (WORLD_SIZE == 2 && channels == 3 && c == 2)
                continue;

            int src_rank = c; // rank-ul care a procesat canalul c (c < used_procs)

            if (src_rank >= WORLD_SIZE)
                continue; // safety

            vector<double> &target =
                (c == 1 ? G_out_flat : B_out_flat);

            target.assign(num_pixels, 0.0);
            MPI_Recv(target.data(), num_pixels, MPI_DOUBLE,
                     src_rank, c, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        }

        // construim imaginea finala din R_out_flat / G_out_flat / B_out_flat
        vector<unsigned char> output(width * height * channels);
        for (int y = 0; y < height; ++y)
        {
            for (int x = 0; x < width; ++x)
            {
                int idx = (y * width + x) * channels;
                int idx_flat = y * width + x;

                output[idx] = static_cast<unsigned char>(
                    max(0.0, min(255.0, R_out_flat[idx_flat])));

                if (channels > 1)
                    output[idx + 1] = static_cast<unsigned char>(
                        max(0.0, min(255.0, G_out_flat[idx_flat])));

                if (channels > 2)
                    output[idx + 2] = static_cast<unsigned char>(
                        max(0.0, min(255.0, B_out_flat[idx_flat])));
            }
        }

        if (!stbi_write_jpg(output_file.c_str(), width, height, channels, output.data(), 90))
        {
            cerr << "Error writing filtered image" << endl;
            MPI_Finalize();
            return 1;
        }

        cout << "Filtered image saved as: " << output_file << endl;
        cout << "Original image saved as: " << output_original << endl;
    }

    MPI_Finalize();
    return 0;
}
