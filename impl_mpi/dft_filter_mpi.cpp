#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_WRITE_IMPLEMENTATION

#include "../stb_image.h"
#include "../stb_image_write.h"

#include <bits/stdc++.h>
#include <mpi.h>

#define THRESHOLD_FACTOR 0.001

using namespace std;

const double PI = M_PI;

vector<complex<double>> dft_1d(const vector<complex<double>> &signal) {
    int N = signal.size();
    vector<complex<double>> result(N, 0);

    for (int k = 0; k < N; ++k) {
        for (int n = 0; n < N; ++n) {
            double angle = 2.0 * PI * k * n / N;
            complex<double> expo(cos(angle), -sin(angle));
            result[k] += signal[n] * expo;
        }
    }

    return result;
}

vector<complex<double>> idft_1d(const vector<complex<double>> &signal) {
    int N = signal.size();
    vector<complex<double>> result(N, 0);

    for (int k = 0; k < N; ++k) {
        for (int n = 0; n < N; ++n) {
            double angle = 2.0 * PI * k * n / N;
            complex<double> expo(cos(angle), sin(angle));
            result[k] += signal[n] * expo;
        }
        result[k] /= N;
    }

    return result;
}

// DFT 2D / IDFT 2D - PARALELIZARE PE RÂNDURI/COLOANE
// Distribuim randurile/coloanele intre procese
// Fiecare proces apelează dft_1d secvențial pentru datele sale

vector<vector<complex<double>>> dft_2d(const vector<vector<complex<double>>> &image, MPI_Comm comm) {
    int rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    int rows = image.size();
    int cols = image[0].size();

    vector<vector<complex<double>>> temp(rows, vector<complex<double>>(cols));
    vector<vector<complex<double>>> result(rows, vector<complex<double>>(cols));

    //1. Distribuie randurile între procese
    int chunk_size = (rows + size - 1) / size;
    int start_row = rank * chunk_size;
    int end_row = min(start_row + chunk_size, rows);

    // Fiecare proces apeleaza dft_1d secvențial pentru randurile sale
    for (int i = start_row; i < end_row; ++i) {
        temp[i] = dft_1d(image[i]);
    }

    // Fiecare proces trimite randurile sale catre toate celelalte
    for (int i = 0; i < rows; ++i) {
        int owner = min(i / chunk_size, size - 1);
        MPI_Bcast(temp[i].data(), cols * 2, MPI_DOUBLE, owner, comm);
    }

    MPI_Barrier(comm);

    //2. Distribuie coloanele între procese
    int col_chunk_size = (cols + size - 1) / size;
    int start_col = rank * col_chunk_size;
    int end_col = min(start_col + col_chunk_size, cols);

    // Proceseaza coloanele cu dft_1d secvențial
    vector<vector<complex<double>>> local_result(rows, vector<complex<double>>(cols, 0));
    for (int j = start_col; j < end_col; ++j) {
        vector<complex<double>> column(rows);
        for (int i = 0; i < rows; ++i) {
            column[i] = temp[i][j];
        }

        vector<complex<double>> transformed_col = dft_1d(column);

        for (int i = 0; i < rows; ++i) {
            local_result[i][j] = transformed_col[i];
        }
    }

    // Combinare rezultate
    for (int j = 0; j < cols; ++j) {
        int owner = min(j / col_chunk_size, size - 1);
        vector<double> col_data(rows * 2);

        if (rank == owner) {
            for (int i = 0; i < rows; ++i) {
                col_data[i * 2] = local_result[i][j].real();
                col_data[i * 2 + 1] = local_result[i][j].imag();
            }
        }

        MPI_Bcast(col_data.data(), rows * 2, MPI_DOUBLE, owner, comm);

        for (int i = 0; i < rows; ++i) {
            result[i][j] = complex<double>(col_data[i * 2], col_data[i * 2 + 1]);
        }
    }

    MPI_Barrier(comm);

    return result;
}

vector<vector<complex<double>>> idft_2d(const vector<vector<complex<double>>> &freq, MPI_Comm comm) {
    int rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    int rows = freq.size();
    int cols = freq[0].size();

    vector<vector<complex<double>>> temp(rows, vector<complex<double>>(cols));
    vector<vector<complex<double>>> result(rows, vector<complex<double>>(cols));

    //1. Distribuie randurile intre procese
    int chunk_size = (rows + size - 1) / size;
    int start_row = rank * chunk_size;
    int end_row = min(start_row + chunk_size, rows);

    for (int i = start_row; i < end_row; ++i) {
        temp[i] = idft_1d(freq[i]);
    }

    for (int i = 0; i < rows; ++i) {
        int owner = min(i / chunk_size, size - 1);
        MPI_Bcast(temp[i].data(), cols * 2, MPI_DOUBLE, owner, comm);
    }

    MPI_Barrier(comm);

    //2. Distribuie coloanele intre procese
    int col_chunk_size = (cols + size - 1) / size;
    int start_col = rank * col_chunk_size;
    int end_col = min(start_col + col_chunk_size, cols);

    vector<vector<complex<double>>> local_result(rows, vector<complex<double>>(cols, 0));
    for (int j = start_col; j < end_col; ++j) {
        vector<complex<double>> column(rows);
        for (int i = 0; i < rows; ++i) {
            column[i] = temp[i][j];
        }

        vector<complex<double>> transformed_col = idft_1d(column);

        for (int i = 0; i < rows; ++i) {
            local_result[i][j] = transformed_col[i];
        }
    }

    // Combinare rezultate
    for (int j = 0; j < cols; ++j) {
        int owner = min(j / col_chunk_size, size - 1);
        vector<double> col_data(rows * 2);

        if (rank == owner) {
            for (int i = 0; i < rows; ++i) {
                col_data[i * 2] = local_result[i][j].real();
                col_data[i * 2 + 1] = local_result[i][j].imag();
            }
        }

        MPI_Bcast(col_data.data(), rows * 2, MPI_DOUBLE, owner, comm);

        for (int i = 0; i < rows; ++i) {
            result[i][j] = complex<double>(col_data[i * 2], col_data[i * 2 + 1]);
        }
    }

    MPI_Barrier(comm);

    return result;
}

void compress_channel_fft(const vector<vector<double>> &channel,
                          vector<vector<double>> &output,
                          int width, int height,
                          MPI_Comm comm) {
    int rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    output.resize(height, vector<double>(width, 0));

    // Conversie la complex (fiecare proces face asta - date replicate)
    vector<vector<complex<double>>> complex_channel(height, vector<complex<double>>(width));
    for (int i = 0; i < height; ++i) {
        for (int j = 0; j < width; ++j) {
            complex_channel[i][j] = complex<double>(channel[i][j], 0);
        }
    }
    vector<vector<complex<double>>> freq_domain = dft_2d(complex_channel, comm);

    // #pragma omp parallel for reduction(max:max_magnitude)
    int chunk_size = (height + size - 1) / size;
    int start_i = rank * chunk_size;
    int end_i = min(start_i + chunk_size, height);

    double local_max = 0.0;
    for (int i = start_i; i < end_i; ++i) {
        for (int j = 0; j < width; ++j) {
            double mag = abs(freq_domain[i][j]);
            if (mag > local_max) {
                local_max = mag;
            }
        }
    }

    // MPI reduction pentru max (echivalent cu reduction(max:))
    double global_max = 0.0;
    MPI_Allreduce(&local_max, &global_max, 1, MPI_DOUBLE, MPI_MAX, comm);

    double threshold = global_max * THRESHOLD_FACTOR;

    // #pragma omp parallel for reduction(+:coeffs_kept)
    int local_coeffs = 0;
    for (int i = start_i; i < end_i; ++i) {
        for (int j = 0; j < width; ++j) {
            if (abs(freq_domain[i][j]) < threshold) {
                freq_domain[i][j] = complex<double>(0, 0);
            } else {
                local_coeffs++;
            }
        }
    }

    int global_coeffs = 0;
    MPI_Allreduce(&local_coeffs, &global_coeffs, 1, MPI_INT, MPI_SUM, comm);


    for (int i = 0; i < height; ++i) {
        int owner = min(i / chunk_size, size - 1);
        MPI_Bcast(freq_domain[i].data(), width * 2, MPI_DOUBLE, owner, comm);
    }

    MPI_Barrier(comm);

    if (rank == 0) {
        cout << "  Max magnitude: " << global_max << ", Threshold: " << threshold << endl;
        cout << "  Coefficients kept: " << global_coeffs << "/" << (width * height)
             << " (" << (100.0 * global_coeffs / (width * height)) << "%)" << endl;
    }

    vector<vector<complex<double>>> reconstructed = idft_2d(freq_domain, comm);

    // Extrage partea reală
    for (int i = 0; i < height; ++i) {
        for (int j = 0; j < width; ++j) {
            output[i][j] = reconstructed[i][j].real();
        }
    }
}

int main(int argc, char *argv[]) {
    MPI_Init(&argc, &argv);

    int world_rank, world_size;
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    string input_file;
    string output_file = "mpi_filtered_dft.jpg";
    string output_original = "mpi_original_copy.jpg";

    if (argc == 2) {
        input_file = argv[1];
    } else {
        if (world_rank == 0) {
            cerr << "Usage: " << argv[0] << " <input_image>" << endl;
        }
        MPI_Finalize();
        return 1;
    }

    int width, height, channels;
    unsigned char *img = nullptr;
    vector<vector<double>> R, G, B;

    // Doar procesul 0 citește imaginea
    if (world_rank == 0) {
        img = stbi_load(input_file.c_str(), &width, &height, &channels, 0);
        if (!img) {
            cerr << "Image can't be read: " << input_file << endl;
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        cout << "Image successfully loaded " << width << "x" << height
             << ", Nr channels: " << channels << endl;

        if (!stbi_write_jpg(output_original.c_str(), width, height, channels, img, 90)) {
            cerr << "Error writing copy image" << endl;
            stbi_image_free(img);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        // Extrage canalele
        R.resize(height, vector<double>(width, 0));
        G.resize(height, vector<double>(width, 0));
        B.resize(height, vector<double>(width, 0));

        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                int idx = (y * width + x) * channels;
                R[y][x] = img[idx];
                G[y][x] = (channels > 1) ? img[idx + 1] : R[y][x];
                B[y][x] = (channels > 2) ? img[idx + 2] : R[y][x];
            }
        }
        stbi_image_free(img);
    }

    // Broadcast dimensiunile imaginii
    MPI_Bcast(&width, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&height, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&channels, 1, MPI_INT, 0, MPI_COMM_WORLD);

    if (world_rank != 0) {
        R.resize(height, vector<double>(width, 0));
        G.resize(height, vector<double>(width, 0));
        B.resize(height, vector<double>(width, 0));
    }

    // Broadcast datele canalelor
    for (int i = 0; i < height; ++i) {
        MPI_Bcast(R[i].data(), width, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Bcast(G[i].data(), width, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Bcast(B[i].data(), width, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    }

    vector<vector<double>> R_comp, G_comp, B_comp;

    if (world_size >= 3) {
        int color = world_rank % 3;  // 0=Red, 1=Green, 2=Blue

        MPI_Comm channel_comm;
        MPI_Comm_split(MPI_COMM_WORLD, color, world_rank, &channel_comm);

        int channel_rank;
        MPI_Comm_rank(channel_comm, &channel_rank);

        for (int c = 0; c < 3; ++c) {
            if (color == c && channel_rank == 0) {
                const char* names[] = {"Red", "Green", "Blue"};
                cout << "Processing " << names[c] << " channel on process group " << c << "..." << endl;
            }
            MPI_Barrier(MPI_COMM_WORLD);
        }

        if (color == 0) {
            compress_channel_fft(R, R_comp, width, height, channel_comm);
        } else if (color == 1) {
            compress_channel_fft(G, G_comp, width, height, channel_comm);
        } else {
            compress_channel_fft(B, B_comp, width, height, channel_comm);
        }

        if (color != 0) R_comp.resize(height, vector<double>(width, 0));
        if (color != 1) G_comp.resize(height, vector<double>(width, 0));
        if (color != 2) B_comp.resize(height, vector<double>(width, 0));

        int red_root = 0;
        int green_root = 1;
        int blue_root = 2;

        for (int i = 0; i < height; ++i) {
            MPI_Bcast(R_comp[i].data(), width, MPI_DOUBLE, red_root, MPI_COMM_WORLD);
            MPI_Bcast(G_comp[i].data(), width, MPI_DOUBLE, green_root, MPI_COMM_WORLD);
            MPI_Bcast(B_comp[i].data(), width, MPI_DOUBLE, blue_root, MPI_COMM_WORLD);
        }

        MPI_Comm_free(&channel_comm);

    } else {
        if (world_rank == 0) {
            cout << "Processing Red channel..." << endl;
        }
        compress_channel_fft(R, R_comp, width, height, MPI_COMM_WORLD);

        if (world_rank == 0) {
            cout << "Processing Green channel..." << endl;
        }
        compress_channel_fft(G, G_comp, width, height, MPI_COMM_WORLD);

        if (world_rank == 0) {
            cout << "Processing Blue channel..." << endl;
        }
        compress_channel_fft(B, B_comp, width, height, MPI_COMM_WORLD);
    }

    MPI_Barrier(MPI_COMM_WORLD);

    if (world_rank == 0) {
        vector<unsigned char> output(width * height * channels);
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                int idx = (y * width + x) * channels;
                output[idx] = static_cast<unsigned char>(max(0.0, min(255.0, R_comp[y][x])));
                if (channels > 1)
                    output[idx + 1] = static_cast<unsigned char>(max(0.0, min(255.0, G_comp[y][x])));
                if (channels > 2)
                    output[idx + 2] = static_cast<unsigned char>(max(0.0, min(255.0, B_comp[y][x])));
            }
        }

        if (!stbi_write_jpg(output_file.c_str(), width, height, channels, output.data(), 90)) {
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