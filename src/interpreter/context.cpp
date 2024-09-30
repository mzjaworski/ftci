#include "../../include/ftci/interpreter/context.hpp"
#include "../../include/ftci/exception/program_halted.hpp"

mz::ftci::interpreter::context::context(const int32_t ir_count, const int32_t or_count, const int32_t gpr_count): ir_count(ir_count), or_count(or_count), gpr_count(gpr_count) {}

mz::ftci::interpreter::context& mz::ftci::interpreter::context::add_instruction(const std::shared_ptr<mz::ftci::instruction::instruction>& instruction) {
    is.add_instruction(instruction);
    return *this;
}

std::shared_ptr<mz::ftci::interpreter::program_state> mz::ftci::interpreter::context::interpret(const std::vector<float>& opcodes, const torch::Tensor& data) const {
    // fetch all registered instructions
    const auto& instructions = is.supported_instructions();

    // verify that instruction set has at least one instruction
    if (instructions.empty())
        throw std::invalid_argument("instruction set is empty!");

    // find instruction consuming the most opcodes
    const auto widest_instruction_iterator = std::ranges::max_element(instructions,
        [](const auto& lhs, const auto& rhs) -> bool { return lhs->opcode_budget() < rhs->opcode_budget(); });
    const size_t widest_instruction = (*widest_instruction_iterator)->opcode_budget();

    if (widest_instruction == 0)
        throw std::invalid_argument("widest instruction has invalid size of 0");

    // initialize program state
    auto ps = std::make_shared<program_state>(
        mz::ftci::storage::input_registers(ir_count, data),
        mz::ftci::storage::output_registers(or_count, data),
        mz::ftci::storage::general_purpose_registers(gpr_count, data),
        mz::ftci::storage::status_registers(),
        0, 0
    );

    // map program to instructions and remove dead code
    // TODO

    // execute program
    try {
        while (ps->pc < opcodes.size()) {
            // get next instruction
            const auto opcode = opcodes[ps->pc++];
            const auto& instruction = is[opcode];

            // store current program counter and instruction budget
            const size_t current_program_counter = ps->pc;
            const size_t instruction_budget = instruction->opcode_budget();

            // compute maximum expected program counter
            const size_t expected_program_counter = current_program_counter + instruction_budget;
            const size_t alignment_boundary = current_program_counter + widest_instruction;

            // verify that we have enough leftover opcodes to run this instruction
            if (expected_program_counter > opcodes.size())
                throw mz::ftci::exception::program_halted();

            // create constant span of instruction_budget width
            const std::span<const float>& opcode_range = {std::next(opcodes.cbegin(), static_cast<long>(current_program_counter)), instruction_budget};

            // execute instruction
            is[opcode]->safe_execute(ps, opcode_range);

            // store program counter after execution
            const size_t final_program_counter = ps->pc;

            // check if pc points to a valid address
            if (final_program_counter > opcodes.size())
                throw mz::ftci::exception::program_halted();

            // check if pc after executing instruction is within its expected boundaries
            // if it isn't jump was performed, as a result we can't/shouldn't ensure proper alignment
            if (expected_program_counter >= final_program_counter)
                ps->pc += alignment_boundary - final_program_counter;
        }
    } catch (const mz::ftci::exception::program_halted&) {}

    // return final state
    return ps;
}
