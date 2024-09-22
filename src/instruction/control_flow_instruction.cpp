#include "../../include/ftci/instruction/control_flow_instruction.hpp"

mz::ftci::instruction::control_flow_instruction::control_flow_instruction(const size_t opcode_budget): instruction(opcode_budget) {}

void mz::ftci::instruction::control_flow_instruction::safe_execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) {
    // store expected program counter after execution
    const size_t expected_program_counter = ps->pc + this->opcode_cost();

    // verify that we have enough leftover opcodes to run this instruction
    if (expected_program_counter > opcodes.size())
        throw mz::ftci::exception::program_halted(); // TODO do we really want to just halt?

    // increment instruction counter and run instruction
    ps->ic += 1; this->execute(ps, opcodes);

    // store program counter after execution
    const size_t actual_program_counter = ps->pc;

    // check if pc points to a valid address after control flow adjustment
    if (actual_program_counter > opcodes.size())
        throw mz::ftci::exception::program_halted(); // TODO do we really want to just halt?

    // if no jump was performed we have to align instruction to its boundaries
    if (actual_program_counter < expected_program_counter)
        ps->pc += expected_program_counter - actual_program_counter;
}
