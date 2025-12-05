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

typedef struct {
    pthread_mutex_t mutex;
    pthread_cond_t cond;
    int count;
    int total;
    int generation;
} barrier_t;

void barrier_init(barrier_t *barrier, int num_threads) {
    pthread_mutex_init(&barrier->mutex, NULL);
    pthread_cond_init(&barrier->cond, NULL);
    barrier->count = 0;
    barrier->total = num_threads;
    barrier->generation = 0;
}

void barrier_wait(barrier_t *barrier) {
    pthread_mutex_lock(&barrier->mutex);
    int gen = barrier->generation;
    barrier->count++;
    if (barrier->count == barrier->total) {
        barrier->count = 0;
        barrier->generation++;
        pthread_cond_broadcast(&barrier->cond);
    } else {
        while (gen == barrier->generation) {
            pthread_cond_wait(&barrier->cond, &barrier->mutex);
        }
    }
    pthread_mutex_unlock(&barrier->mutex);
}

void barrier_destroy(barrier_t *barrier) {
    pthread_mutex_destroy(&barrier->mutex);
    pthread_cond_destroy(&barrier->cond);
}

// Creeaza NUM_THREADS threaduri pentru fiecare apel

typedef struct {
    int thread_id;
    int num_threads;
    const vector<complex<double>> *signal;
    vector<complex<double>> *result;
    int N;
    bool inverse;
    barrier_t *barrier;
} dft_1d_args_t;

void *dft_1d_worker(void *arg) {
    dft_1d_args_t *args = (dft_1d_args_t *)arg;
    int thread_id = args->thread_id;
    int num_threads = args->num_threads;
    const vector<complex<double>> &signal = *(args->signal);
    vector<complex<double>> &result = *(args->result);
    int N = args->N;
    bool inverse = args->inverse;

    // Distribuie k intre threaduri
    int chunk_size = (N + num_threads - 1) / num_threads;
    int start_k = thread_id * chunk_size;
    int end_k = min(start_k + chunk_size, N);

    for (int k = start_k; k < end_k; ++k) {
        result[k] = complex<double>(0, 0);
        for (int n = 0; n < N; ++n) {
            double angle = 2.0 * PI * k * n / N;
            complex<double> expo;
            if (inverse) {
                expo = complex<double>(cos(angle), sin(angle));
            } else {
                expo = complex<double>(cos(angle), -sin(angle));
            }
            result[k] += signal[n] * expo;
        }
        if (inverse) {
            result[k] /= N;
        }
    }

    // Bariera implicita la sfarsitul
    barrier_wait(args->barrier);

    return NULL;
}

// Creeaza 12 threaduri pentru parallel for pe k
vector<complex<double>> dft_1d(const vector<complex<double>> &signal) {
    int N = signal.size();
    vector<complex<double>> result(N, 0);

    pthread_t threads[NUM_THREADS];
    dft_1d_args_t args[NUM_THREADS];
    barrier_t barrier;
    barrier_init(&barrier, NUM_THREADS);

    for (int i = 0; i < NUM_THREADS; ++i) {
        args[i].thread_id = i;
        args[i].num_threads = NUM_THREADS;
        args[i].signal = &signal;
        args[i].result = &result;
        args[i].N = N;
        args[i].inverse = false;
        args[i].barrier = &barrier;
        pthread_create(&threads[i], NULL, dft_1d_worker, &args[i]);
    }

    for (int i = 0; i < NUM_THREADS; ++i) {
        pthread_join(threads[i], NULL);
    }

    barrier_destroy(&barrier);
    return result;
}

vector<complex<double>> idft_1d(const vector<complex<double>> &signal) {
    int N = signal.size();
    vector<complex<double>> result(N, 0);

    pthread_t threads[NUM_THREADS];
    dft_1d_args_t args[NUM_THREADS];
    barrier_t barrier;
    barrier_init(&barrier, NUM_THREADS);

    for (int i = 0; i < NUM_THREADS; ++i) {
        args[i].thread_id = i;
        args[i].num_threads = NUM_THREADS;
        args[i].signal = &signal;
        args[i].result = &result;
        args[i].N = N;
        args[i].inverse = true;
        args[i].barrier = &barrier;
        pthread_create(&threads[i], NULL, dft_1d_worker, &args[i]);
    }

    for (int i = 0; i < NUM_THREADS; ++i) {
        pthread_join(threads[i], NULL);
    }

    barrier_destroy(&barrier);
    return result;
}

typedef struct {
    int thread_id;
    int num_threads;
    const vector<vector<complex<double>>> *input;
    vector<vector<complex<double>>> *output;
    int rows;
    barrier_t *barrier;
} dft_2d_row_args_t;

// Worker pentru faza pe randuri in dft_2d
// NESTED: fiecare thread apeleaza dft_1d care creeaza alte 12 threaduri
void *dft_2d_row_worker(void *arg) {
    dft_2d_row_args_t *args = (dft_2d_row_args_t *)arg;
    int thread_id = args->thread_id;
    int num_threads = args->num_threads;
    const vector<vector<complex<double>>> &input = *(args->input);
    vector<vector<complex<double>>> &output = *(args->output);
    int rows = args->rows;

    // Distribuie randurile
    int chunk_size = (rows + num_threads - 1) / num_threads;
    int start_i = thread_id * chunk_size;
    int end_i = min(start_i + chunk_size, rows);

    for (int i = start_i; i < end_i; ++i) {
        // Apelează dft_1d - NESTED PARALLELISM
        // dft_1d va crea alte 12 threaduri intern
        output[i] = dft_1d(input[i]);
    }

    // Bariera implicita la sfarsitul parallel for
    barrier_wait(args->barrier);

    return NULL;
}

// Worker pentru faza pe randuri in idft_2d
void *idft_2d_row_worker(void *arg) {
    dft_2d_row_args_t *args = (dft_2d_row_args_t *)arg;
    int thread_id = args->thread_id;
    int num_threads = args->num_threads;
    const vector<vector<complex<double>>> &input = *(args->input);
    vector<vector<complex<double>>> &output = *(args->output);
    int rows = args->rows;

    int chunk_size = (rows + num_threads - 1) / num_threads;
    int start_i = thread_id * chunk_size;
    int end_i = min(start_i + chunk_size, rows);

    for (int i = start_i; i < end_i; ++i) {
        // NESTED: idft_1d creeaza alte 12 threaduri
        output[i] = idft_1d(input[i]);
    }

    barrier_wait(args->barrier);

    return NULL;
}

typedef struct {
    int thread_id;
    int num_threads;
    const vector<vector<complex<double>>> *input;
    vector<vector<complex<double>>> *output;
    int rows;
    int cols;
    barrier_t *barrier;
} dft_2d_col_args_t;

// Worker pentru faza pe coloane in dft_2d
void *dft_2d_col_worker(void *arg) {
    dft_2d_col_args_t *args = (dft_2d_col_args_t *)arg;
    int thread_id = args->thread_id;
    int num_threads = args->num_threads;
    const vector<vector<complex<double>>> &input = *(args->input);
    vector<vector<complex<double>>> &output = *(args->output);
    int rows = args->rows;
    int cols = args->cols;

    // Distribuie coloanele
    int chunk_size = (cols + num_threads - 1) / num_threads;
    int start_j = thread_id * chunk_size;
    int end_j = min(start_j + chunk_size, cols);

    for (int j = start_j; j < end_j; ++j) {
        // Extrage coloana
        vector<complex<double>> column(rows);
        for (int i = 0; i < rows; ++i) {
            column[i] = input[i][j];
        }

        // NESTED: dft_1d creeaza alte 12 threaduri
        vector<complex<double>> transformed_col = dft_1d(column);

        for (int i = 0; i < rows; ++i) {
            output[i][j] = transformed_col[i];
        }
    }

    barrier_wait(args->barrier);

    return NULL;
}

// Worker pentru faza pe coloane in idft_2d
void *idft_2d_col_worker(void *arg) {
    dft_2d_col_args_t *args = (dft_2d_col_args_t *)arg;
    int thread_id = args->thread_id;
    int num_threads = args->num_threads;
    const vector<vector<complex<double>>> &input = *(args->input);
    vector<vector<complex<double>>> &output = *(args->output);
    int rows = args->rows;
    int cols = args->cols;

    int chunk_size = (cols + num_threads - 1) / num_threads;
    int start_j = thread_id * chunk_size;
    int end_j = min(start_j + chunk_size, cols);

    for (int j = start_j; j < end_j; ++j) {
        vector<complex<double>> column(rows);
        for (int i = 0; i < rows; ++i) {
            column[i] = input[i][j];
        }

        // NESTED: idft_1d creeaza alte 12 threaduri
        vector<complex<double>> transformed_col = idft_1d(column);

        for (int i = 0; i < rows; ++i) {
            output[i][j] = transformed_col[i];
        }
    }

    barrier_wait(args->barrier);

    return NULL;
}

vector<vector<complex<double>>> dft_2d(const vector<vector<complex<double>>> &image) {
    int rows = image.size();
    int cols = image[0].size();

    vector<vector<complex<double>>> temp(rows, vector<complex<double>>(cols));
    vector<vector<complex<double>>> result(rows, vector<complex<double>>(cols));

    {
        pthread_t threads[NUM_THREADS];
        dft_2d_row_args_t args[NUM_THREADS];
        barrier_t barrier;
        barrier_init(&barrier, NUM_THREADS);

        for (int i = 0; i < NUM_THREADS; ++i) {
            args[i].thread_id = i;
            args[i].num_threads = NUM_THREADS;
            args[i].input = &image;
            args[i].output = &temp;
            args[i].rows = rows;
            args[i].barrier = &barrier;
            pthread_create(&threads[i], NULL, dft_2d_row_worker, &args[i]);
        }

        for (int i = 0; i < NUM_THREADS; ++i) {
            pthread_join(threads[i], NULL);
        }

        barrier_destroy(&barrier);
    }


    {
        pthread_t threads[NUM_THREADS];
        dft_2d_col_args_t args[NUM_THREADS];
        barrier_t barrier;
        barrier_init(&barrier, NUM_THREADS);

        for (int i = 0; i < NUM_THREADS; ++i) {
            args[i].thread_id = i;
            args[i].num_threads = NUM_THREADS;
            args[i].input = &temp;
            args[i].output = &result;
            args[i].rows = rows;
            args[i].cols = cols;
            args[i].barrier = &barrier;
            pthread_create(&threads[i], NULL, dft_2d_col_worker, &args[i]);
        }

        for (int i = 0; i < NUM_THREADS; ++i) {
            pthread_join(threads[i], NULL);
        }

        barrier_destroy(&barrier);
    }

    return result;
}


vector<vector<complex<double>>> idft_2d(const vector<vector<complex<double>>> &freq) {
    int rows = freq.size();
    int cols = freq[0].size();

    vector<vector<complex<double>>> temp(rows, vector<complex<double>>(cols));
    vector<vector<complex<double>>> result(rows, vector<complex<double>>(cols));

    {
        pthread_t threads[NUM_THREADS];
        dft_2d_row_args_t args[NUM_THREADS];
        barrier_t barrier;
        barrier_init(&barrier, NUM_THREADS);

        for (int i = 0; i < NUM_THREADS; ++i) {
            args[i].thread_id = i;
            args[i].num_threads = NUM_THREADS;
            args[i].input = &freq;
            args[i].output = &temp;
            args[i].rows = rows;
            args[i].barrier = &barrier;
            pthread_create(&threads[i], NULL, idft_2d_row_worker, &args[i]);
        }

        for (int i = 0; i < NUM_THREADS; ++i) {
            pthread_join(threads[i], NULL);
        }

        barrier_destroy(&barrier);
    }

    {
        pthread_t threads[NUM_THREADS];
        dft_2d_col_args_t args[NUM_THREADS];
        barrier_t barrier;
        barrier_init(&barrier, NUM_THREADS);

        for (int i = 0; i < NUM_THREADS; ++i) {
            args[i].thread_id = i;
            args[i].num_threads = NUM_THREADS;
            args[i].input = &temp;
            args[i].output = &result;
            args[i].rows = rows;
            args[i].cols = cols;
            args[i].barrier = &barrier;
            pthread_create(&threads[i], NULL, idft_2d_col_worker, &args[i]);
        }

        for (int i = 0; i < NUM_THREADS; ++i) {
            pthread_join(threads[i], NULL);
        }

        barrier_destroy(&barrier);
    }

    return result;
}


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
    barrier_t *barrier;
    pthread_mutex_t *print_mutex;
} compress_args_t;

void *compress_worker(void *arg) {
    compress_args_t *args = (compress_args_t *)arg;
    int thread_id = args->thread_id;
    int num_threads = args->num_threads;
    vector<vector<complex<double>>> &freq_domain = *(args->freq_domain);
    int height = args->height;
    int width = args->width;

    // Distribuie randurile intre threaduri
    int chunk_size = (height + num_threads - 1) / num_threads;
    int start_i = thread_id * chunk_size;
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
    args->local_max[thread_id] = local_max;

    // Bariera implicita la sfarsitul parallel for
    barrier_wait(args->barrier);

    // Thread 0 face reduction max si calculeaza threshold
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

    barrier_wait(args->barrier);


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

    // Bariera implicita la sfarsitul parallel for
    barrier_wait(args->barrier);

    // Thread 0 face reduction +
    if (thread_id == 0) {
        int total = 0;
        for (int t = 0; t < num_threads; ++t) {
            total += args->local_coeffs_kept[t];
        }
        *(args->global_coeffs_kept) = total;
    }

    // Bariera finala
    barrier_wait(args->barrier);

    return NULL;
}

void compress_channel_fft(const vector<vector<double>> &channel,
                          vector<vector<double>> &output,
                          int width, int height,
                          pthread_mutex_t *print_mutex) {
    output.resize(height, vector<double>(width, 0));

    // Conversie la complex
    vector<vector<complex<double>>> complex_channel(height, vector<complex<double>>(width));
    for (int i = 0; i < height; ++i) {
        for (int j = 0; j < width; ++j) {
            complex_channel[i][j] = complex<double>(channel[i][j], 0);
        }
    }

    // dft_2d cu nested parallelism
    vector<vector<complex<double>>> freq_domain = dft_2d(complex_channel);

    // Procesare threshold cu bariere
    double local_max[NUM_THREADS];
    double global_max = 0.0;
    double threshold = 0.0;
    int local_coeffs_kept[NUM_THREADS];
    int global_coeffs_kept = 0;

    pthread_t threads[NUM_THREADS];
    compress_args_t args[NUM_THREADS];
    barrier_t barrier;
    barrier_init(&barrier, NUM_THREADS);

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
        args[i].print_mutex = print_mutex;
        pthread_create(&threads[i], NULL, compress_worker, &args[i]);
    }

    for (int i = 0; i < NUM_THREADS; ++i) {
        pthread_join(threads[i], NULL);
    }

    barrier_destroy(&barrier);

    pthread_mutex_lock(print_mutex);
    cout << "  Max magnitude: " << global_max << ", Threshold: " << threshold << endl;
    cout << "  Coefficients kept: " << global_coeffs_kept << "/" << (width * height)
         << " (" << (100.0 * global_coeffs_kept / (width * height)) << "%)" << endl;
    pthread_mutex_unlock(print_mutex);

    // idft_2d cu nested parallelism
    vector<vector<complex<double>>> reconstructed = idft_2d(freq_domain);

    // Extrage partea reala
    for (int i = 0; i < height; ++i) {
        for (int j = 0; j < width; ++j) {
            output[i][j] = reconstructed[i][j].real();
        }
    }
}

typedef struct {
    const vector<vector<double>> *channel;
    vector<vector<double>> *output;
    int width;
    int height;
    const char *channel_name;
    pthread_mutex_t *print_mutex;
    int thread_num;
} channel_section_args_t;

void *channel_section_worker(void *arg) {
    channel_section_args_t *args = (channel_section_args_t *)arg;

    pthread_mutex_lock(args->print_mutex);
    cout << "Processing " << args->channel_name << " channel on thread "
         << args->thread_num << "..." << endl;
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

    // Extrage canalele R, G, B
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

    pthread_t channel_threads[3];
    channel_section_args_t channel_args[3];
    pthread_mutex_t print_mutex;
    pthread_mutex_init(&print_mutex, NULL);

    // Red
    channel_args[0].channel = &R;
    channel_args[0].output = &R_comp;
    channel_args[0].width = width;
    channel_args[0].height = height;
    channel_args[0].channel_name = "Red";
    channel_args[0].print_mutex = &print_mutex;
    channel_args[0].thread_num = 0;

    // Green
    channel_args[1].channel = &G;
    channel_args[1].output = &G_comp;
    channel_args[1].width = width;
    channel_args[1].height = height;
    channel_args[1].channel_name = "Green";
    channel_args[1].print_mutex = &print_mutex;
    channel_args[1].thread_num = 1;

    // Blue
    channel_args[2].channel = &B;
    channel_args[2].output = &B_comp;
    channel_args[2].width = width;
    channel_args[2].height = height;
    channel_args[2].channel_name = "Blue";
    channel_args[2].print_mutex = &print_mutex;
    channel_args[2].thread_num = 2;

    for (int i = 0; i < 3; ++i) {
        pthread_create(&channel_threads[i], NULL, channel_section_worker, &channel_args[i]);
    }

    // Bariera implicita la sfarsitul parallel sections
    for (int i = 0; i < 3; ++i) {
        pthread_join(channel_threads[i], NULL);
    }

    pthread_mutex_destroy(&print_mutex);

    // Reconstruieste imaginea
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