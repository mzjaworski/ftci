//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

// run the same dense instruction twice and inspect the counters for the run.

#include <ftci/ftci.hpp>

#include <torch/torch.h>

#include <iostream>
#include <memory>
#include <vector>

int main() {
    const auto inputs = torch::tensor({{1.0f, 2.0f, 3.0f}});
    const auto parameters = torch::tensor({{2.0f, 1.0f}});  // weight and bias for 2x + 1

    mz::ftci::interpreter::context context(0, 1);
    context.add_instruction(std::make_shared<mz::ftci::instruction::dense>(
        1,      // max input registers to read
        0,      // max working registers to read
        1,      // max output registers to write
        0,      // max working registers to write
        "none"  // use the affine result directly
    ));

    // each row selects the dense instruction, gives the read and write counts,
    // then selects the parameter row, output register, and input register.
    const std::vector<float> opcodes = {
        0.0f,  1.0f, 0.0f, 1.0f, 0.0f,  0.0f, 0.0f, 0.0f,
        0.0f,  1.0f, 0.0f, 1.0f, 0.0f,  0.0f, 0.0f, 0.0f,
    };

    const auto state = context.interpret(opcodes, inputs, parameters);

    // each step reads one input register, writes one output register, and uses
    // two parameter values. the counters add these accesses across both steps.
    const auto& stats = state->stats;
    using counter = mz::ftci::interpreter::statistics::type;
    std::cout << "instructions executed " << stats.get(counter::instructions_executed) << '\n';
    std::cout << "input register reads " << stats.get(counter::input_register_access) << '\n';
    std::cout << "output register writes " << stats.get(counter::output_register_access) << '\n';
    std::cout << "parameter values read " << stats.get(counter::external_memory_access) << '\n';
}
