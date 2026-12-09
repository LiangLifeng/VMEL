// Each positive slot keeps its original row and mass. Moves permute species labels.
#include <algorithm>
#include <cstdint>
#include <random>

namespace {
int find_species(int begin, int end, const int* species, int label) {
    for (int i = begin; i < end; ++i) {
        if (species[i] == label) return i;
    }
    return -1;
}

int exchange(int a, int b, const int* rows, const int* ptr, const int* bins,
             bool binned, int* species, std::uint8_t* visited) {
    const int left = species[a], right = species[b];
    if (left == right || (binned && bins[a] != bins[b])) return 0;

    const int i = rows[a], j = rows[b];
    if (i == j) {
        std::swap(species[a], species[b]);
        visited[a] = visited[b] = 1;
        return 1;
    }

    const int cross_a = find_species(ptr[i], ptr[i + 1], species, right);
    const int cross_b = find_species(ptr[j], ptr[j + 1], species, left);
    if (cross_a < 0 && cross_b < 0) {
        std::swap(species[a], species[b]);
        visited[a] = visited[b] = 1;
        return 2;
    }
    if (cross_a >= 0 && cross_b >= 0 && (!binned || bins[cross_a] == bins[cross_b])) {
        std::swap(species[a], species[cross_a]);
        std::swap(species[b], species[cross_b]);
        visited[a] = visited[b] = visited[cross_a] = visited[cross_b] = 1;
        return 3;
    }
    return 0;
}
}  // namespace

// Public entry for the exact transition/reverse test.
extern "C" int e04_pair(int a, int b, const int* rows, const int* ptr, const int* bins,
                        int binned, int* species, std::uint8_t* visited) {
    return exchange(a, b, rows, ptr, bins, binned != 0, species, visited);
}

extern "C" void e04_exchange(
    std::uint64_t seed, std::uint64_t attempts, int nnz,
    const int* rows, const int* ptr, const int* bins, const int* grouped_slots,
    const int* first, const int* last, int binned,
    const int* cohorts, int* species, std::uint8_t* visited, std::uint64_t* counts) {
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<int> choose_slot(0, nnz - 1);
    std::uniform_int_distribution<int> choose_move(0, 7);
    for (std::uint64_t iteration = 0; iteration < attempts; ++iteration) {
        const int a = choose_slot(rng);
        const int mode = choose_move(rng);
        auto* tally = counts + 5 * cohorts[rows[a]];
        ++tally[0];
        if (mode == 0) {
            ++tally[1];
            continue;
        }
        int b;
        if (mode <= 2) {
            const int row = rows[a];
            std::uniform_int_distribution<int> other(ptr[row], ptr[row + 1] - 1);
            b = other(rng);
        } else {
            std::uniform_int_distribution<int> other(first[a], last[a] - 1);
            b = grouped_slots[other(rng)];
        }
        const int accepted_move = exchange(a, b, rows, ptr, bins, binned != 0, species, visited);
        if (accepted_move != 0) ++tally[accepted_move + 1];
    }
}
