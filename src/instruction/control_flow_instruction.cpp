#include "../../include/ftci/instruction/control_flow_instruction.hpp"
#include "../../include/ftci/exception/program_halted.hpp"
#include "../../include/ftci/exception/inconsistent_state.hpp"

mz::ftci::instruction::control_flow_instruction::control_flow_instruction(const size_t opcode_budget): instruction(opcode_budget) {}

void mz::ftci::instruction::control_flow_instruction::safe_execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) {
    const size_t instruction_size = this->opcode_cost();

    // store initial and expected program counters
    const size_t current_program_counter = ps->pc;
    const size_t expected_program_counter = current_program_counter + instruction_size;

    // verify that we have enough leftover opcodes to run this instruction
    if (expected_program_counter > opcodes.size())
        throw mz::ftci::exception::program_halted();

    // create constant span of _opcode_budget width
    const std::span<const float>& opcode_range = {std::next(opcodes.cbegin(), static_cast<long>(current_program_counter)), instruction_size};

    // increment instruction counter
    ps->ic += 1;

    // execute instruction
    this->adjust_codomain(ps, opcode_range);
    this->adjust_input_range(ps, opcode_range);
    this->execute(ps, opcode_range);

    // store program counter after execution
    const size_t final_program_counter = ps->pc;

    // check if pc points to a valid address after control flow adjustment
    if (final_program_counter > opcodes.size())
        throw mz::ftci::exception::program_halted(); // TODO do we really want to just halt?

    // if no jump was performed we have to align instruction to its boundaries
    if (final_program_counter < expected_program_counter)
        ps->pc += expected_program_counter - final_program_counter;
}
