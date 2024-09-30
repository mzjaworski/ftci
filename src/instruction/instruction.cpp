#include "../../include/ftci/instruction/instruction.hpp"
#include "../../include/ftci/exception/program_halted.hpp"
#include "../../include/ftci/exception/inconsistent_state.hpp"

mz::ftci::instruction::instruction::instruction(const size_t opcode_budget): _opcode_budget(opcode_budget) {}

void mz::ftci::instruction::instruction::execute(std::shared_ptr<mz::ftci::interpreter::program_state>, const std::span<const float>&) {
    throw std::logic_error("not implemented");
}

void mz::ftci::instruction::instruction::adjust_input_range(std::shared_ptr<mz::ftci::interpreter::program_state>, const std::span<const float>&) {
    // on default we do nothing
}

void mz::ftci::instruction::instruction::adjust_codomain(std::shared_ptr<mz::ftci::interpreter::program_state>, const std::span<const float>&) {
    // TODO add support of interval arithmetic
}

void mz::ftci::instruction::instruction::safe_execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) {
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

    // prohibit users from touching program counter
    if (final_program_counter != current_program_counter)
        throw mz::ftci::exception::inconsistent_state("Instruction derived classes shouldn't touch program counter!");

    // move program counter to the correct place
    ps->pc += instruction_size;
}

/**
* Maximum opcode budget allocated for this instruction
*/
size_t mz::ftci::instruction::instruction::opcode_cost() const {
    return _opcode_budget;
}
