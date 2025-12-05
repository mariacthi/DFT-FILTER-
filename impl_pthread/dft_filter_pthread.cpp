#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_WRITE_IMPLEMENTATION

#include "../stb_image.h"
#include "../stb_image_write.h"

#include <bits/stdc++.h>
#include <pthread.h>

#define THRESHOLD_FACTOR 0.001
#define NUM_THREADS 12

using namespace std;

const double PI = M_PI;

// ============= DFT 1D (Sequential - no nested parallelism) =============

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

// ============= DFT 2D with pthreads (parallel rows/cols) =============

typedef struct {
    int thread_id;
    int num_threads;
    const vector<vector<complex<double>>> *input;
    vector<vector<complex<double>>> *output;
    int rows;
    bool inverse;
    pthread_barrier_t *barrier;
} dft_2d_row_args_t;

void *dft_2d_row_worker(void *arg) {
    dft_2d_row_args_t *args = (dft_2d_row_args_t *)arg;
    int thread_id = args->thread_id;
    int num_threads = args->num_threads;
    const vector<vector<complex<double>>> &input = *(args->input);
    vector<vector<complex<double>>> &output = *(args->output);
    int rows = args->rows;
    bool inverse = args->inverse;
    
    int chunk_size = (rows + num_threads - 1) / num_threads;
    int start_i = thread_id * chunk_size;
    int end_i = min(start_i + chunk_size, rows);
    
    for (int i = start_i; i < end_i; ++i) {
        output[i] = inverse ? idft_1d(input[i]) : dft_1d(input[i]);
    }
    
    pthread_barrier_wait(args->barrier);
    return NULL;
}

typedef struct {
    int thread_id;
    int num_threads;
    const vector<vector<complex<double>>> *input;
    vector<vector<complex<double>>> *output;
    int rows;
    int cols;
    bool inverse;
    pthread_barrier_t *barrier;
} dft_2d_col_args_t;

void *dft_2d_col_worker(void *arg) {
    dft_2d_col_args_t *args = (dft_2d_col_args_t *)arg;
    int thread_id = args->thread_id;
    int num_threads = args->num_threads;
    const vector<vector<complex<double>>> &input = *(args->input);
    vector<vector<complex<double>>> &output = *(args->output);
    int rows = args->rows;
    int cols = args->cols;
    bool inverse = args->inverse;
    
    int chunk_size = (cols + num_threads - 1) / num_threads;
    int start_j = thread_id * chunk_size;
    int end_j = min(start_j + chunk_size, cols);
    
    for (int j = start_j; j < end_j; ++j) {
        vector<complex<double>> column(rows);
        for (int i = 0; i < rows; ++i) {
            column[i] = input[i][j];
        }
        
        vector<complex<double>> transformed_col = inverse ? idft_1d(column) : dft_1d(column);
        
        for (int i = 0; i < rows; ++i) {
            output[i][j] = transformed_col[i];
        }
    }
    
    pthread_barrier_wait(args->barrier);
    return NULL;
}

vector<vector<complex<double>>> dft_2d(const vector<vector<complex<double>>> &image) {
    int rows = image.size();
    int cols = image[0].size();
    
    vector<vector<complex<double>>> temp(rows, vector<complex<double>>(cols));
    vector<vector<complex<double>>> result(rows, vector<complex<double>>(cols));
    
    // Phase 1: Transform rows
    {
        pthread_t threads[NUM_THREADS];
        dft_2d_row_args_t args[NUM_THREADS];
        pthread_barrier_t barrier;
        pthread_barrier_init(&barrier, NULL, NUM_THREADS);
        
        for (int i = 0; i < NUM_THREADS; ++i) {
            args[i].thread_id = i;
            args[i].num_threads = NUM_THREADS;
            args[i].input = &image;
            args[i].output = &temp;
            args[i].rows = rows;
            args[i].inverse = false;
            args[i].barrier = &barrier;
            pthread_create(&threads[i], NULL, dft_2d_row_worker, &args[i]);
        }
        
        for (int i = 0; i < NUM_THREADS; ++i) {
            pthread_join(threads[i], NULL);
        }
        
        pthread_barrier_destroy(&barrier);
    }
    
    // Phase 2: Transform columns
    {
        pthread_t threads[NUM_THREADS];
        dft_2d_col_args_t args[NUM_THREADS];
        pthread_barrier_t barrier;
        pthread_barrier_init(&barrier, NULL, NUM_THREADS);
        
        for (int i = 0; i < NUM_THREADS; ++i) {
            args[i].thread_id = i;
            args[i].num_threads = NUM_THREADS;
            args[i].input = &temp;
            args[i].output = &result;
            args[i].rows = rows;
            args[i].cols = cols;
            args[i].inverse = false;
            args[i].barrier = &barrier;
            pthread_create(&threads[i], NULL, dft_2d_col_worker, &args[i]);
        }
        
        for (int i = 0; i < NUM_THREADS; ++i) {
            pthread_join(threads[i], NULL);
        }
        
        pthread_barrier_destroy(&barrier);
    }
    
    return result;
}

vector<vector<complex<double>>> idft_2d(const vector<vector<complex<double>>> &freq) {
    int rows = freq.size();
    int cols = freq[0].size();
    
    vector<vector<complex<double>>> temp(rows, vector<complex<double>>(cols));
    vector<vector<complex<double>>> result(rows, vector<complex<double>>(cols));
    
    // Phase 1: Transform rows (inverse)
    {
        pthread_t threads[NUM_THREADS];
        dft_2d_row_args_t args[NUM_THREADS];
        pthread_barrier_t barrier;
        pthread_barrier_init(&barrier, NULL, NUM_THREADS);
        
        for (int i = 0; i < NUM_THREADS; ++i) {
            args[i].thread_id = i;
            args[i].num_threads = NUM_THREADS;
            args[i].input = &freq;
            args[i].output = &temp;
            args[i].rows = rows;
            args[i].inverse = true;
            args[i].barrier = &barrier;
            pthread_create(&threads[i], NULL, dft_2d_row_worker, &args[i]);
        }
        
        for (int i = 0; i < NUM_THREADS; ++i) {
            pthread_join(threads[i], NULL);
        }
        
        pthread_barrier_destroy(&barrier);
    }
    
    // Phase 2: Transform columns (inverse)
    {
        pthread_t threads[NUM_THREADS];
        dft_2d_col_args_t args[NUM_THREADS];
        pthread_barrier_t barrier;
        pthread_barrier_init(&barrier, NULL, NUM_THREADS);
        
        for (int i = 0; i < NUM_THREADS; ++i) {
            args[i].thread_id = i;
            args[i].num_threads = NUM_THREADS;
            args[i].input = &temp;
            args[i].output = &result;
            args[i].rows = rows;
            args[i].cols = cols;
            args[i].inverse = true;
            args[i].barrier = &barrier;
            pthread_create(&threads[i], NULL, dft_2d_col_worker, &args[i]);
        }
        
        for (int i = 0; i < NUM_THREADS; ++i) {
            pthread_join(threads[i], NULL);
        }
        
        pthread_barrier_destroy(&barrier);
    }
    
    return result;
}

// ============= COMPRESSION =============

typedef struct {
    int thread_id;
    int num_threads;
    vector<vector<complex<double>>> *freq_domain;
    int height;
    int width;
    double *local_max;
    double *global_max;
    double *threshold;
    int *local_coeffs_kept;
    int *global_coeffs_kept;
    pthread_barrier_t *barrier;
} compress_args_t;

void *compress_worker(void *arg) {
    compress_args_t *args = (compress_args_t *)arg;
    int thread_id = args->thread_id;
    int num_threads = args->num_threads;
    vector<vector<complex<double>>> &freq_domain = *(args->freq_domain);
    int height = args->height;
    int width = args->width;
    
    int chunk_size = (height + num_threads - 1) / num_threads;
    int start_i = thread_id * chunk_size;
    int end_i = min(start_i + chunk_size, height);
    
    // Find local max
    double local_max = 0.0;
    for (int i = start_i; i < end_i; ++i) {
        for (int j = 0; j < width; ++j) {
            double mag = abs(freq_domain[i][j]);
            if (mag > local_max) {
                local_max = mag;
            }
        }
    }
    args->local_max[thread_id] = local_max;
    
    pthread_barrier_wait(args->barrier);
    
    // Thread 0 computes global max and threshold
    if (thread_id == 0) {
        double gmax = 0.0;
        for (int t = 0; t < num_threads; ++t) {
            if (args->local_max[t] > gmax) {
                gmax = args->local_max[t];
            }
        }
        *(args->global_max) = gmax;
        *(args->threshold) = gmax * THRESHOLD_FACTOR;
    }
    
    pthread_barrier_wait(args->barrier);
    
    // Apply threshold
    double threshold = *(args->threshold);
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
    args->local_coeffs_kept[thread_id] = local_coeffs;
    
    pthread_barrier_wait(args->barrier);
    
    // Thread 0 computes total coefficients
    if (thread_id == 0) {
        int total = 0;
        for (int t = 0; t < num_threads; ++t) {
            total += args->local_coeffs_kept[t];
        }
        *(args->global_coeffs_kept) = total;
    }
    
    pthread_barrier_wait(args->barrier);
    
    return NULL;
}

void compress_channel_fft(const vector<vector<double>> &channel,
                          vector<vector<double>> &output,
                          int width, int height,
                          pthread_mutex_t *print_mutex) {
    output.resize(height, vector<double>(width, 0));
    
    // Convert to complex
    vector<vector<complex<double>>> complex_channel(height, vector<complex<double>>(width));
    for (int i = 0; i < height; ++i) {
        for (int j = 0; j < width; ++j) {
            complex_channel[i][j] = complex<double>(channel[i][j], 0);
        }
    }
    
    // Apply DFT
    vector<vector<complex<double>>> freq_domain = dft_2d(complex_channel);
    
    // Threshold processing
    double local_max[NUM_THREADS];
    double global_max = 0.0;
    double threshold = 0.0;
    int local_coeffs_kept[NUM_THREADS];
    int global_coeffs_kept = 0;
    
    pthread_t threads[NUM_THREADS];
    compress_args_t args[NUM_THREADS];
    pthread_barrier_t barrier;
    pthread_barrier_init(&barrier, NULL, NUM_THREADS);
    
    for (int i = 0; i < NUM_THREADS; ++i) {
        args[i].thread_id = i;
        args[i].num_threads = NUM_THREADS;
        args[i].freq_domain = &freq_domain;
        args[i].height = height;
        args[i].width = width;
        args[i].local_max = local_max;
        args[i].global_max = &global_max;
        args[i].threshold = &threshold;
        args[i].local_coeffs_kept = local_coeffs_kept;
        args[i].global_coeffs_kept = &global_coeffs_kept;
        args[i].barrier = &barrier;
        pthread_create(&threads[i], NULL, compress_worker, &args[i]);
    }
    
    for (int i = 0; i < NUM_THREADS; ++i) {
        pthread_join(threads[i], NULL);
    }
    
    pthread_barrier_destroy(&barrier);
    
    pthread_mutex_lock(print_mutex);
    cout << "  Max magnitude: " << global_max << ", Threshold: " << threshold << endl;
    cout << "  Coefficients kept: " << global_coeffs_kept << "/" << (width * height)
         << " (" << (100.0 * global_coeffs_kept / (width * height)) << "%)" << endl;
    pthread_mutex_unlock(print_mutex);
    
    // Apply inverse DFT
    vector<vector<complex<double>>> reconstructed = idft_2d(freq_domain);
    
    // Extract real part
    for (int i = 0; i < height; ++i) {
        for (int j = 0; j < width; ++j) {
            output[i][j] = reconstructed[i][j].real();
        }
    }
}

// ============= MAIN =============

typedef struct {
    const vector<vector<double>> *channel;
    vector<vector<double>> *output;
    int width;
    int height;
    const char *channel_name;
    pthread_mutex_t *print_mutex;
} channel_args_t;

void *channel_worker(void *arg) {
    channel_args_t *args = (channel_args_t *)arg;
    
    pthread_mutex_lock(args->print_mutex);
    cout << "Processing " << args->channel_name << " channel..." << endl;
    pthread_mutex_unlock(args->print_mutex);
    
    compress_channel_fft(*(args->channel), *(args->output),
                         args->width, args->height, args->print_mutex);
    
    return NULL;
}

int main(int argc, char *argv[]) {
    string input_file;
    string output_file = "pthread_filtered_dft.jpg";
    string output_original = "pthread_original_copy.jpg";
    
    if (argc == 2) {
        input_file = argv[1];
    } else {
        cerr << "Usage: " << argv[0] << " <input_image>" << endl;
        return 1;
    }
    
    int width, height, channels;
    unsigned char *img = stbi_load(input_file.c_str(), &width, &height, &channels, 0);
    if (!img) {
        cerr << "Image can't be read: " << input_file << endl;
        return 1;
    }
    
    cout << "Image successfully loaded " << width << "x" << height
         << ", Nr channels: " << channels << endl;
    
    if (!stbi_write_jpg(output_original.c_str(), width, height, channels, img, 90)) {
        cerr << "Error writing copy image" << endl;
        stbi_image_free(img);
        return 1;
    }
    
    // Extract channels
    vector<vector<double>> R(height, vector<double>(width, 0));
    vector<vector<double>> G(height, vector<double>(width, 0));
    vector<vector<double>> B(height, vector<double>(width, 0));
    
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            int idx = (y * width + x) * channels;
            R[y][x] = img[idx];
            G[y][x] = (channels > 1) ? img[idx + 1] : R[y][x];
            B[y][x] = (channels > 2) ? img[idx + 2] : R[y][x];
        }
    }
    stbi_image_free(img);
    
    vector<vector<double>> R_comp, G_comp, B_comp;
    pthread_mutex_t print_mutex;
    pthread_mutex_init(&print_mutex, NULL);
    
    // Process channels in parallel
    pthread_t channel_threads[3];
    channel_args_t channel_args[3];
    
    channel_args[0] = {&R, &R_comp, width, height, "Red", &print_mutex};
    channel_args[1] = {&G, &G_comp, width, height, "Green", &print_mutex};
    channel_args[2] = {&B, &B_comp, width, height, "Blue", &print_mutex};
    
    for (int i = 0; i < 3; ++i) {
        pthread_create(&channel_threads[i], NULL, channel_worker, &channel_args[i]);
    }
    
    for (int i = 0; i < 3; ++i) {
        pthread_join(channel_threads[i], NULL);
    }
    
    pthread_mutex_destroy(&print_mutex);
    
    // Reconstruct image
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
        return 1;
    }
    
    cout << "Filtered image saved as: " << output_file << endl;
    cout << "Original image saved as: " << output_original << endl;
    
    return 0;
}