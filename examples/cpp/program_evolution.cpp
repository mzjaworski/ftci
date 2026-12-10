//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

// find two operations that turn [1, 2, 3] into [3, 5, 7]. run four
// candidate programs, keep the closest match, and try small changes to it.

#include <ftci/ftci.hpp>

#include <ATen/CPUGeneratorImpl.h>
#include <torch/torch.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <memory>
#include <string_view>
#include <utility>
#include <vector>

using program = std::array<int, 2>;

std::vector<program> sample_programs(const std::vector<program>& programs, int count,
                                     const at::Generator& generator) {
    const auto order = torch::randperm(programs.size(), generator);
    std::vector<program> sample;
    for (int index = 0; index < count; ++index) {
        sample.push_back(programs[order[index].item<int>()]);
    }
    return sample;
}

int main(int argc, char* argv[]) {
    std::uint32_t seed = 7;
    if (argc > 2) {
        std::cerr << "usage: program_evolution [seed]\n";
        return 1;
    }
    if (argc == 2) {
        const std::string_view argument = argv[1];
        const auto [end, error] = std::from_chars(argument.begin(), argument.end(), seed);
        if (error != std::errc{} || end != argument.end()) {
            std::cerr << "seed must be an integer between 0 and 4294967295\n";
            return 1;
        }
    }

    // spawn interpreter with one _gpr and one _or register
    mz::ftci::interpreter::context context(1, 1);

    // register range_dense instruction
    context.add_instruction(std::make_shared<mz::ftci::instruction::range_dense>(
        1,      // max input registers to read (_ir)
        1,      // max working registers to read (_gpr)
        1,      // max output registers to write (_or)
        1,      // max working registers to write (_gpr)
        "none"  // no activation function
    ));

    // define program inputs and parameters
    const auto inputs = torch::tensor({{1.0f, 2.0f, 3.0f}});
    const auto target = torch::tensor({3.0f, 5.0f, 7.0f});

    // each candidate chooses two rows from the same table.
    const std::array operation_names = {"double", "add 1", "subtract 1", "negate"};
    const auto parameters = torch::tensor({
                        // {weight, bias}
        {2.0f, 0.0f},   // double
        {1.0f, 1.0f},   // add 1
        {1.0f, -1.0f},  // subtract 1
        {-1.0f, 0.0f},  // negate
    });

    constexpr int population_size = 4;
    constexpr int generation_count = 4;
    const auto operation_count = static_cast<int>(operation_names.size());
    const auto generator = at::detail::createCPUGenerator(seed);

    // sample the first four programs from every possible pair of operations.
    // run with the same seed to make the same choices each time.
    std::vector<program> programs;
    for (int first = 0; first < operation_count; ++first) {
        for (int second = 0; second < operation_count; ++second) {
            programs.push_back({first, second});
        }
    }
    auto population = sample_programs(programs, population_size, generator);

    for (int generation = 1; generation <= generation_count; ++generation) {
        std::vector<std::pair<float, program>> ranked;
        for (const auto& candidate : population) {
            const auto [first, second] = candidate;

            // specify program code for this candidate
            const std::vector<float> opcodes = {
                0.0f,                       // select range_dense
                1.0f, 0.0f,                 // read 1 register starting at _ir[0]
                0.0f, 0.0f,                 // read 0 from _gpr, so the start index is unused
                0.0f, 0.0f,                 // write to 0 in _or, so the start index is unused
                1.0f, 0.0f,                 // write to 1 register starting at _gpr[0]
                static_cast<float>(first),  // use _dst[first]
                                            // interpreted as range_dense[_ir[0], _, _, _gpr[0], _dst[first]]

                0.0f,                        // select range_dense
                0.0f, 0.0f,                  // read 0 from _ir, so the start index is unused
                1.0f, 0.0f,                  // read 1 register starting at _gpr[0]
                1.0f, 0.0f,                  // write to 1 register starting at _or[0]
                0.0f, 0.0f,                  // write to 0 in _gpr, so the start index is unused
                static_cast<float>(second),  // use _dst[second]
                                             // interpreted as range_dense[_, _gpr[0], _or[0], _, _dst[second]]
            };

            // run program and fetch machine state after execution
            const auto state = context.interpret(opcodes, inputs, parameters);
            const auto prediction = state->_or[0].get_data();

            // the score is the average distance from the three targets.
            // zero means the program matches every target.
            const float error = (prediction - target).abs().mean().item<float>();
            ranked.emplace_back(error, candidate);
        }

        std::sort(ranked.begin(), ranked.end());
        std::cout << "generation " << generation << '\n';
        for (const auto& [error, candidate] : ranked) {
            const auto [first, second] = candidate;
            std::cout << "  " << operation_names[first] << ", then " << operation_names[second]
                      << " (mean absolute error " << error << ")\n";
        }

        if (generation == generation_count) {
            break;
        }

        // keep the best program so the next round starts with a known result.
        // fill the other three spots with programs that change one operation.
        const auto& parent = ranked.front().second;
        std::vector<program> mutations;
        for (std::size_t position = 0; position < parent.size(); ++position) {
            for (int operation = 0; operation < operation_count; ++operation) {
                if (operation == parent[position]) {
                    continue;
                }

                auto child = parent;
                child[position] = operation;
                mutations.push_back(child);
            }
        }

        population = sample_programs(mutations, population_size - 1, generator);
        population.insert(population.begin(), parent);
    }
}
