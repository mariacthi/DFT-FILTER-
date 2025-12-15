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

vector<vector<complex<double>>> dft_2d(const vector<vector<complex<double>>> &image, MPI_Comm comm) {
    int rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    int rows = image.size();
    int cols = image[0].size();

    // Calculate sendcounts and displacements for rows
    vector<int> sendcounts(size), displs(size);
    int base_chunk = rows / size;
    int remainder = rows % size;

    int offset = 0;
    for (int i = 0; i < size; ++i) {
        sendcounts[i] = (base_chunk + (i < remainder ? 1 : 0)) * cols * 2;
        displs[i] = offset;
        offset += sendcounts[i];
    }

    int local_rows = base_chunk + (rank < remainder ? 1 : 0);

    // Flatten image data for scattering
    vector<double> flat_image;
    if (rank == 0) {
        flat_image.resize(rows * cols * 2);
        for (int i = 0; i < rows; ++i) {
            for (int j = 0; j < cols; ++j) {
                flat_image[i * cols * 2 + j * 2] = image[i][j].real();
                flat_image[i * cols * 2 + j * 2 + 1] = image[i][j].imag();
            }
        }
    }

    // Scatter rows to all processes
    vector<double> local_data(local_rows * cols * 2);
    MPI_Scatterv(flat_image.data(), sendcounts.data(), displs.data(), MPI_DOUBLE,
                 local_data.data(), sendcounts[rank], MPI_DOUBLE, 0, comm);

    // Convert back to complex and process rows
    vector<vector<complex<double>>> local_rows_data(local_rows, vector<complex<double>>(cols));
    for (int i = 0; i < local_rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            local_rows_data[i][j] = complex<double>(
                local_data[i * cols * 2 + j * 2],
                local_data[i * cols * 2 + j * 2 + 1]
            );
        }
        local_rows_data[i] = dft_1d(local_rows_data[i]);
    }

    // Flatten processed rows
    for (int i = 0; i < local_rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            local_data[i * cols * 2 + j * 2] = local_rows_data[i][j].real();
            local_data[i * cols * 2 + j * 2 + 1] = local_rows_data[i][j].imag();
        }
    }

    // Gather all rows back
    vector<double> gathered_rows;
    if (rank == 0) {
        gathered_rows.resize(rows * cols * 2);
    }
    MPI_Gatherv(local_data.data(), sendcounts[rank], MPI_DOUBLE,
                gathered_rows.data(), sendcounts.data(), displs.data(), MPI_DOUBLE, 0, comm);

    // Broadcast the result to all processes
    if (rank != 0) {
        gathered_rows.resize(rows * cols * 2);
    }
    MPI_Bcast(gathered_rows.data(), rows * cols * 2, MPI_DOUBLE, 0, comm);

    // Convert to matrix form
    vector<vector<complex<double>>> temp(rows, vector<complex<double>>(cols));
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            temp[i][j] = complex<double>(
                gathered_rows[i * cols * 2 + j * 2],
                gathered_rows[i * cols * 2 + j * 2 + 1]
            );
        }
    }

    // Now process columns - distribute columns among processes
    vector<int> col_sendcounts(size), col_displs(size);
    int base_col_chunk = cols / size;
    int col_remainder = cols % size;

    offset = 0;
    for (int i = 0; i < size; ++i) {
        col_sendcounts[i] = (base_col_chunk + (i < col_remainder ? 1 : 0)) * rows * 2;
        col_displs[i] = offset;
        offset += col_sendcounts[i];
    }

    int local_cols = base_col_chunk + (rank < col_remainder ? 1 : 0);

    // Transpose and flatten for column processing
    vector<double> flat_cols(cols * rows * 2);
    for (int j = 0; j < cols; ++j) {
        for (int i = 0; i < rows; ++i) {
            flat_cols[j * rows * 2 + i * 2] = temp[i][j].real();
            flat_cols[j * rows * 2 + i * 2 + 1] = temp[i][j].imag();
        }
    }

    // Scatter columns
    vector<double> local_cols_data(local_cols * rows * 2);
    MPI_Scatterv(flat_cols.data(), col_sendcounts.data(), col_displs.data(), MPI_DOUBLE,
                 local_cols_data.data(), col_sendcounts[rank], MPI_DOUBLE, 0, comm);

    // Process columns
    vector<vector<complex<double>>> local_cols_complex(local_cols, vector<complex<double>>(rows));
    for (int j = 0; j < local_cols; ++j) {
        for (int i = 0; i < rows; ++i) {
            local_cols_complex[j][i] = complex<double>(
                local_cols_data[j * rows * 2 + i * 2],
                local_cols_data[j * rows * 2 + i * 2 + 1]
            );
        }
        local_cols_complex[j] = dft_1d(local_cols_complex[j]);
    }

    // Flatten processed columns
    for (int j = 0; j < local_cols; ++j) {
        for (int i = 0; i < rows; ++i) {
            local_cols_data[j * rows * 2 + i * 2] = local_cols_complex[j][i].real();
            local_cols_data[j * rows * 2 + i * 2 + 1] = local_cols_complex[j][i].imag();
        }
    }

    // Gather columns back
    MPI_Gatherv(local_cols_data.data(), col_sendcounts[rank], MPI_DOUBLE,
                flat_cols.data(), col_sendcounts.data(), col_displs.data(), MPI_DOUBLE, 0, comm);

    // Broadcast result
    MPI_Bcast(flat_cols.data(), cols * rows * 2, MPI_DOUBLE, 0, comm);

    // Convert back to row-major matrix
    vector<vector<complex<double>>> result(rows, vector<complex<double>>(cols));
    for (int j = 0; j < cols; ++j) {
        for (int i = 0; i < rows; ++i) {
            result[i][j] = complex<double>(
                flat_cols[j * rows * 2 + i * 2],
                flat_cols[j * rows * 2 + i * 2 + 1]
            );
        }
    }

    return result;
}

vector<vector<complex<double>>> idft_2d(const vector<vector<complex<double>>> &freq, MPI_Comm comm) {
    int rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    int rows = freq.size();
    int cols = freq[0].size();

    // Calculate sendcounts and displacements
    vector<int> sendcounts(size), displs(size);
    int base_chunk = rows / size;
    int remainder = rows % size;

    int offset = 0;
    for (int i = 0; i < size; ++i) {
        sendcounts[i] = (base_chunk + (i < remainder ? 1 : 0)) * cols * 2;
        displs[i] = offset;
        offset += sendcounts[i];
    }

    int local_rows = base_chunk + (rank < remainder ? 1 : 0);

    // Flatten and scatter rows
    vector<double> flat_freq;
    if (rank == 0) {
        flat_freq.resize(rows * cols * 2);
        for (int i = 0; i < rows; ++i) {
            for (int j = 0; j < cols; ++j) {
                flat_freq[i * cols * 2 + j * 2] = freq[i][j].real();
                flat_freq[i * cols * 2 + j * 2 + 1] = freq[i][j].imag();
            }
        }
    }

    vector<double> local_data(local_rows * cols * 2);
    MPI_Scatterv(flat_freq.data(), sendcounts.data(), displs.data(), MPI_DOUBLE,
                 local_data.data(), sendcounts[rank], MPI_DOUBLE, 0, comm);

    // Process rows with IDFT
    vector<vector<complex<double>>> local_rows_data(local_rows, vector<complex<double>>(cols));
    for (int i = 0; i < local_rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            local_rows_data[i][j] = complex<double>(
                local_data[i * cols * 2 + j * 2],
                local_data[i * cols * 2 + j * 2 + 1]
            );
        }
        local_rows_data[i] = idft_1d(local_rows_data[i]);
    }

    // Flatten processed rows
    for (int i = 0; i < local_rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            local_data[i * cols * 2 + j * 2] = local_rows_data[i][j].real();
            local_data[i * cols * 2 + j * 2 + 1] = local_rows_data[i][j].imag();
        }
    }

    // Gather rows
    vector<double> gathered_rows;
    if (rank == 0) {
        gathered_rows.resize(rows * cols * 2);
    }
    MPI_Gatherv(local_data.data(), sendcounts[rank], MPI_DOUBLE,
                gathered_rows.data(), sendcounts.data(), displs.data(), MPI_DOUBLE, 0, comm);

    // Broadcast
    if (rank != 0) {
        gathered_rows.resize(rows * cols * 2);
    }
    MPI_Bcast(gathered_rows.data(), rows * cols * 2, MPI_DOUBLE, 0, comm);

    // Convert to matrix
    vector<vector<complex<double>>> temp(rows, vector<complex<double>>(cols));
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            temp[i][j] = complex<double>(
                gathered_rows[i * cols * 2 + j * 2],
                gathered_rows[i * cols * 2 + j * 2 + 1]
            );
        }
    }

    // Process columns
    vector<int> col_sendcounts(size), col_displs(size);
    int base_col_chunk = cols / size;
    int col_remainder = cols % size;

    offset = 0;
    for (int i = 0; i < size; ++i) {
        col_sendcounts[i] = (base_col_chunk + (i < col_remainder ? 1 : 0)) * rows * 2;
        col_displs[i] = offset;
        offset += col_sendcounts[i];
    }

    int local_cols = base_col_chunk + (rank < col_remainder ? 1 : 0);

    // Transpose and flatten
    vector<double> flat_cols(cols * rows * 2);
    for (int j = 0; j < cols; ++j) {
        for (int i = 0; i < rows; ++i) {
            flat_cols[j * rows * 2 + i * 2] = temp[i][j].real();
            flat_cols[j * rows * 2 + i * 2 + 1] = temp[i][j].imag();
        }
    }

    // Scatter columns
    vector<double> local_cols_data(local_cols * rows * 2);
    MPI_Scatterv(flat_cols.data(), col_sendcounts.data(), col_displs.data(), MPI_DOUBLE,
                 local_cols_data.data(), col_sendcounts[rank], MPI_DOUBLE, 0, comm);

    // Process columns
    vector<vector<complex<double>>> local_cols_complex(local_cols, vector<complex<double>>(rows));
    for (int j = 0; j < local_cols; ++j) {
        for (int i = 0; i < rows; ++i) {
            local_cols_complex[j][i] = complex<double>(
                local_cols_data[j * rows * 2 + i * 2],
                local_cols_data[j * rows * 2 + i * 2 + 1]
            );
        }
        local_cols_complex[j] = idft_1d(local_cols_complex[j]);
    }

    // Flatten processed columns
    for (int j = 0; j < local_cols; ++j) {
        for (int i = 0; i < rows; ++i) {
            local_cols_data[j * rows * 2 + i * 2] = local_cols_complex[j][i].real();
            local_cols_data[j * rows * 2 + i * 2 + 1] = local_cols_complex[j][i].imag();
        }
    }

    // Gather columns
    MPI_Gatherv(local_cols_data.data(), col_sendcounts[rank], MPI_DOUBLE,
                flat_cols.data(), col_sendcounts.data(), col_displs.data(), MPI_DOUBLE, 0, comm);

    // Broadcast
    MPI_Bcast(flat_cols.data(), cols * rows * 2, MPI_DOUBLE, 0, comm);

    // Convert back to row-major
    vector<vector<complex<double>>> result(rows, vector<complex<double>>(cols));
    for (int j = 0; j < cols; ++j) {
        for (int i = 0; i < rows; ++i) {
            result[i][j] = complex<double>(
                flat_cols[j * rows * 2 + i * 2],
                flat_cols[j * rows * 2 + i * 2 + 1]
            );
        }
    }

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

    // Convert to complex
    vector<vector<complex<double>>> complex_channel(height, vector<complex<double>>(width));
    for (int i = 0; i < height; ++i) {
        for (int j = 0; j < width; ++j) {
            complex_channel[i][j] = complex<double>(channel[i][j], 0);
        }
    }

    vector<vector<complex<double>>> freq_domain = dft_2d(complex_channel, comm);

    // Find max magnitude using scatter/gather pattern
    vector<int> sendcounts(size), displs(size);
    int base_chunk = height / size;
    int remainder = height % size;

    int offset = 0;
    for (int i = 0; i < size; ++i) {
        sendcounts[i] = base_chunk + (i < remainder ? 1 : 0);
        displs[i] = offset;
        offset += sendcounts[i];
    }

    int local_rows = sendcounts[rank];
    double local_max = 0.0;

    int start_row = displs[rank];
    int end_row = start_row + local_rows;

    for (int i = start_row; i < end_row; ++i) {
        for (int j = 0; j < width; ++j) {
            double mag = abs(freq_domain[i][j]);
            if (mag > local_max) {
                local_max = mag;
            }
        }
    }

    double global_max = 0.0;
    MPI_Allreduce(&local_max, &global_max, 1, MPI_DOUBLE, MPI_MAX, comm);

    double threshold = global_max * THRESHOLD_FACTOR;

    // Apply threshold
    int local_coeffs = 0;
    for (int i = start_row; i < end_row; ++i) {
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

    // Share modified frequency data using Allgatherv
    vector<double> flat_freq(height * width * 2);
    vector<double> local_freq(local_rows * width * 2);

    for (int i = 0; i < local_rows; ++i) {
        for (int j = 0; j < width; ++j) {
            local_freq[i * width * 2 + j * 2] = freq_domain[start_row + i][j].real();
            local_freq[i * width * 2 + j * 2 + 1] = freq_domain[start_row + i][j].imag();
        }
    }

    vector<int> gather_counts(size), gather_displs(size);
    for (int i = 0; i < size; ++i) {
        gather_counts[i] = sendcounts[i] * width * 2;
        gather_displs[i] = displs[i] * width * 2;
    }

    MPI_Allgatherv(local_freq.data(), gather_counts[rank], MPI_DOUBLE,
                   flat_freq.data(), gather_counts.data(), gather_displs.data(),
                   MPI_DOUBLE, comm);

    // Reconstruct freq_domain from gathered data
    for (int i = 0; i < height; ++i) {
        for (int j = 0; j < width; ++j) {
            freq_domain[i][j] = complex<double>(
                flat_freq[i * width * 2 + j * 2],
                flat_freq[i * width * 2 + j * 2 + 1]
            );
        }
    }

    if (rank == 0) {
        cout << "  Max magnitude: " << global_max << ", Threshold: " << threshold << endl;
        cout << "  Coefficients kept: " << global_coeffs << "/" << (width * height)
             << " (" << (100.0 * global_coeffs / (width * height)) << "%)" << endl;
    }

    vector<vector<complex<double>>> reconstructed = idft_2d(freq_domain, comm);

    // Extract real part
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
    string output_file = "hibrid_filtered_dft.jpg";
    string output_original = "hibrid_original_copy.jpg";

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

    // Only process 0 reads the image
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

        // Extract channels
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

    // Broadcast dimensions
    MPI_Bcast(&width, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&height, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&channels, 1, MPI_INT, 0, MPI_COMM_WORLD);

    if (world_rank != 0) {
        R.resize(height, vector<double>(width, 0));
        G.resize(height, vector<double>(width, 0));
        B.resize(height, vector<double>(width, 0));
    }

    // Broadcast channel data using scatter pattern would be better, but keeping simple broadcast here
    // since it's one-time operation at the start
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
