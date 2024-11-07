#include "../../include/ftci/instruction/instruction.hpp"
#include "../../include/ftci/exception/inconsistent_state.hpp"

mz::ftci::instruction::instruction::instruction(const std::size_t opcode_budget): _opcode_budget(opcode_budget) {}

void mz::ftci::instruction::instruction::execute(std::shared_ptr<mz::ftci::interpreter::program_state>, const std::span<const float>&) {
    throw std::logic_error("not implemented");
}

void mz::ftci::instruction::instruction::update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state>, const std::span<const float>&) {
    // by default we do nothing
}

void mz::ftci::instruction::instruction::update_codomain(std::shared_ptr<mz::ftci::interpreter::program_state>, const std::span<const float>&) {
    // TODO add support of interval arithmetic
}

void mz::ftci::instruction::instruction::safe_execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    // store initial program counter
    const std::size_t current_program_counter = ps->pc;

    // increment instruction counter
    ps->ic += 1;

    // execute instruction
    this->update_codomain(ps, opcodes);
    this->update_index_range(ps, opcodes);
    this->execute(ps, opcodes);

    // check if users touched program counter if yes we are in inconsistent state
    if (ps->pc != current_program_counter)
        throw mz::ftci::exception::inconsistent_state("Instruction derived classes shouldn't touch program counter!");
}

std::size_t mz::ftci::instruction::instruction::opcode_budget() const {
    return _opcode_budget;
}

std::size_t mz::ftci::instruction::instruction::memory_budget() const {
    return 0;
}
