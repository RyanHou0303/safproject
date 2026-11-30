// Exact point-process log likelihood for two models given the same observed path.
// Excitation uses ten source histories; for the unmarked model each additional
// large-execution source simply repeats the ordinary execution coefficients.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

extern "C" int score_day(
    int64_t n, const int64_t *time, const int32_t *target, const int32_t *source,
    int d, int sources, int k, const double *beta, int bins, int64_t bin_ns,
    const double *mu, const double *alpha, int ninterval, const int64_t *interval,
    double *counts, double *event_log_rate, double *integral) {
    const int width = sources * k;
    std::vector<double> state(width), decay(k), excitation_integral(width, 0.);
    std::vector<double> alpha_rate(2 * d * width), exposure(bins, 0.);
    std::vector<int64_t> jumps(sources);
    for (int i = 0; i < 2 * d * width; ++i)
        alpha_rate[i] = alpha[i] * beta[(i % width) % k];
    int64_t pos = 0;
    for (int v = 0; v < ninterval; ++v) {
        const int64_t left = interval[2 * v], right = interval[2 * v + 1];
        for (int b = 0; b < bins; ++b) {
            const int64_t a = std::max(left, b * bin_ns);
            const int64_t z = std::min(right, (b + 1) * bin_ns);
            if (a < z) exposure[b] += (z - a) * 1e-9;
        }
        std::fill(state.begin(), state.end(), 0.);
        std::fill(jumps.begin(), jumps.end(), 0);
        int64_t clock = left;
        auto advance = [&](int64_t now) {
            const double dt = (now - clock) * 1e-9;
            for (int h = 0; h < k; ++h) decay[h] = std::exp(-beta[h] * dt);
            for (int j = 0; j < sources; ++j)
                for (int h = 0; h < k; ++h) state[j * k + h] *= decay[h];
            clock = now;
        };
        if (pos < n && time[pos] <= left) return 1;
        while (pos < n && time[pos] <= right) {
            int64_t first = pos;
            advance(time[first]);
            while (pos < n && time[pos] == time[first]) ++pos;
            const int bin = static_cast<int>((time[first] - 1) / bin_ns);
            if (bin < 0 || bin >= bins) return 2;
            for (int64_t p = first; p < pos; ++p) {
                const int dim = target[p];
                counts[dim] += 1.;
                for (int m = 0; m < 2; ++m) {
                    const int row = m * d + dim;
                    const double *a = alpha_rate.data() + row * width;
                    double lambda = mu[row * bins + bin];
                    for (int j = 0; j < width; ++j) lambda += a[j] * state[j];
                    if (!(lambda > 0.) || !std::isfinite(lambda)) return 3;
                    event_log_rate[row] += std::log(lambda);
                }
            }
            // Events at exactly the same timestamp see only strictly prior events.
            for (int64_t p = first; p < pos; ++p) {
                const int j = source[p];
                jumps[j] += 1;
                for (int h = 0; h < k; ++h) state[j * k + h] += 1.;
            }
        }
        advance(right);
        // For dR = -beta R dt + dN with zero initial state,
        // the integral of beta R over this interval is N - R(end).
        for (int j = 0; j < sources; ++j)
            for (int h = 0; h < k; ++h)
                excitation_integral[j * k + h] += jumps[j] - state[j * k + h];
    }
    if (pos != n) return 4;
    for (int row = 0; row < 2 * d; ++row) {
        for (int b = 0; b < bins; ++b) integral[row] += mu[row * bins + b] * exposure[b];
        for (int j = 0; j < width; ++j) integral[row] += alpha[row * width + j] * excitation_integral[j];
    }
    return 0;
}
