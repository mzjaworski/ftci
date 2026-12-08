//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

// find a program that doubles each input and adds one.
// start with four candidates and use the best one to build each new generation.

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

    const auto inputs = torch::tensor({{1.0f, 2.0f, 3.0f}});
    const auto target = torch::tensor({3.0f, 5.0f, 7.0f});

    // a program selects two rows from this table. each row holds a weight and bias.
    const std::array operation_names = {"double", "add 1", "subtract 1", "negate"};
    const auto parameters = torch::tensor({
        {2.0f, 0.0f},   // double
        {1.0f, 1.0f},   // add 1
        {1.0f, -1.0f},  // subtract 1
        {-1.0f, 0.0f},  // negate
    });

    // one working register carries the first operation's result to the second.
    mz::ftci::interpreter::context context(1, 1);
    context.add_instruction(std::make_shared<mz::ftci::instruction::range_linear>(
        1, 1, 1, 1, "none"
    ));

    constexpr int population_size = 4;
    constexpr int generation_count = 4;
    const auto operation_count = static_cast<int>(operation_names.size());
    const auto generator = at::detail::createCPUGenerator(seed);

    // choose four different programs from all pairs of operations.
    // the seed controls both this draw and the choice of variants later on.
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

            // each instruction starts with its number and ends with a parameter row.
            // in between, each pair gives a register count and a starting index.
            // the read line lists input registers first, then working registers.
            // the write line lists output registers first, then working registers.
            const std::vector<float> opcodes = {
                // first operation
                0.0f,
                1.0f, 0.0f,  0.0f, 0.0f,  // read the input
                0.0f, 0.0f,  1.0f, 0.0f,  // save the result in the working register
                static_cast<float>(first),

                // second operation
                0.0f,
                0.0f, 0.0f,  1.0f, 0.0f,  // read the working register
                1.0f, 0.0f,  0.0f, 0.0f,  // write the result to the output register
                static_cast<float>(second),
            };

            // score the program by averaging its absolute errors on the three inputs.
            const auto state = context.interpret(opcodes, inputs, parameters);
            const auto prediction = state->_or[0].get_data();
            const float error = (prediction - target).abs().mean().item<float>();
            ranked.emplace_back(error, candidate);
        }

        // show the closest matches first.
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

        // carry the best program forward. fill the other slots by sampling
        // variants that replace one of its two operations.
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
