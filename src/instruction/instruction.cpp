#include "../../include/ftci/instruction/instruction.hpp"

mz::ftci::instruction::instruction::instruction(const size_t opcode_budget): _opcode_budget(opcode_budget) {}

void mz::ftci::instruction::instruction::execute(std::shared_ptr<mz::ftci::interpreter::program_state>, const std::vector<float>&) {
    throw std::logic_error("not implemented");
}

void mz::ftci::instruction::instruction::safe_execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) {
    // store expected program counter after execution
    const size_t expected_program_counter = ps->pc + this->opcode_cost();

    // verify that we have enough leftover opcodes to run this instruction
    if (expected_program_counter > opcodes.size())
        throw mz::ftci::exception::program_halted(); // TODO do we really want to just halt?

    // increment instruction counter and run instruction
    ps->ic += 1; this->execute(ps, opcodes);

    // store program counter after execution
    const size_t actual_program_counter = ps->pc;

    // if actual program counter is greater than expected program counter we are in inconsistent state
    if (actual_program_counter > expected_program_counter)
        throw mz::ftci::exception::inconsistent_state("Instruction consumed more opcodes than the allocated budget allows!");

    // move program counter to the correct place
    ps->pc += expected_program_counter - actual_program_counter;
}

/**
* Maximum opcode budget allocated for this instruction
*/
size_t mz::ftci::instruction::instruction::opcode_cost() const {
    return _opcode_budget;
}
