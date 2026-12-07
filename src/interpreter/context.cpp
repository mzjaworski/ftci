//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

#include "../../include/ftci/interpreter/context.hpp"
#include "../../include/ftci/exception/program_halted.hpp"

mz::ftci::interpreter::context::context(const int32_t gpr_count, const int32_t or_count): gpr_count(gpr_count), or_count(or_count) {}

mz::ftci::interpreter::context& mz::ftci::interpreter::context::add_instruction(const std::shared_ptr<mz::ftci::instruction::instruction>& instruction) {
    is.add_instruction(instruction);
    return *this;
}

const std::vector<std::shared_ptr<mz::ftci::instruction::instruction>>& mz::ftci::interpreter::context::get_instructions() const {
    return is.get_instructions();
}

std::shared_ptr<mz::ftci::interpreter::program_state> mz::ftci::interpreter::context::interpret(const std::vector<float>& opcodes, const std::shared_ptr<mz::ftci::interpreter::program_state>& program_state) const {

    // fetch all registered instructions
    const auto& instructions = is.get_instructions();

    // verify that instruction set has at least one instruction
    if (instructions.empty())
        throw std::invalid_argument("instruction set is empty!");

    // find instruction consuming the most opcodes
    const auto widest_instruction_iterator = std::ranges::max_element(instructions,
        [](const auto& lhs, const auto& rhs) -> bool { return lhs->opcode_budget() < rhs->opcode_budget(); });
    const size_t widest_instruction = (*widest_instruction_iterator)->opcode_budget();

    // verify size of the widest instruction
    if (widest_instruction == 0)
        throw std::invalid_argument("widest instruction has invalid size of 0");

    // execute program
    try {
        while (program_state->pc < opcodes.size()) {
            // get next instruction
            const auto opcode = opcodes[program_state->pc++];
            const auto& instruction = is[opcode];

            // store current program counter and instruction budget
            const size_t current_program_counter = program_state->pc;
            const size_t instruction_budget = instruction->opcode_budget();

            // compute maximum expected program counter
            const size_t expected_program_counter = current_program_counter + instruction_budget;
            const size_t alignment_boundary = current_program_counter + widest_instruction;

            // verify that we have enough leftover opcodes to run this instruction
            if (expected_program_counter > opcodes.size())
                throw mz::ftci::exception::program_halted();

            // create constant span of instruction_budget width
            const std::span<const float>& opcode_range = {std::next(opcodes.cbegin(), static_cast<long>(current_program_counter)), instruction_budget};

            // execute instruction, adjust valid boundaries and compute function codomain
            is[opcode]->safe_execute(program_state, opcode_range);

            // store program counter after execution
            const size_t final_program_counter = program_state->pc;

            // check if pc points to a valid address
            if (final_program_counter > opcodes.size())
                throw mz::ftci::exception::program_halted();

            // check if pc after executing instruction is within its expected boundaries
            // if it isn't jump was performed, as a result we can't/shouldn't ensure proper alignment
            if (expected_program_counter >= final_program_counter)
                program_state->pc += alignment_boundary - final_program_counter;
        }
    } catch (const mz::ftci::exception::program_halted&) {}

    // return final state
    return program_state;
}

std::shared_ptr<mz::ftci::interpreter::program_state> mz::ftci::interpreter::context::interpret(const std::vector<float>& opcodes, const torch::Tensor& input, const std::optional<torch::Tensor>& data) const {

    // query for input data information
    const auto input_type = input.scalar_type();
    const auto device = input.device();

    // fetch passed external memory data
    const torch::Tensor external_memory = data.value_or(torch::zeros({1, 1}, at::TensorOptions{}.dtype(input_type).device(device)));

    // define factory function
    const auto& register_group_factory = [](const torch::Tensor& input, const std::string& name) -> auto {
        return [=, counter = 0]() mutable -> mz::ftci::storage::memory_register {
            const torch::Tensor data = input[counter % input.sizes().front()];
            return {data, std::format("{}[{}]", name, counter++)};
        };
    };

    // initialize program state
    auto ps = std::make_shared<program_state>(
        mz::ftci::storage::register_group(input.sizes().front(), register_group_factory(input, "IR")),
        mz::ftci::storage::register_group(gpr_count, register_group_factory(torch::zeros_like(input, at::TensorOptions{}.dtype(input_type).device(device)), "GPR")),
        mz::ftci::storage::register_group(or_count, register_group_factory(torch::zeros_like(input, at::TensorOptions{}.dtype(input_type).device(device)), "OR")),
        mz::ftci::storage::register_group(external_memory.sizes().front(), register_group_factory(external_memory, "DST")),
        mz::ftci::storage::status_registers(),
        0,
        mz::ftci::interpreter::statistics()
    );

    return interpret(opcodes, ps);
}
