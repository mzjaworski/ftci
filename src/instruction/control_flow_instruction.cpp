#include "../../include/ftci/instruction/control_flow_instruction.hpp"

mz::ftci::instruction::control_flow_instruction::control_flow_instruction(const size_t opcode_budget): instruction(opcode_budget) {}

void mz::ftci::instruction::control_flow_instruction::safe_execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    // execute instruction
    this->update_codomain(ps, opcodes);
    this->update_index_range(ps, opcodes);
    this->execute(ps, opcodes);
    this->update_statistics(ps, opcodes);

    // increment instruction counter
    ps->stats.increment(mz::ftci::interpreter::statistics::type::instructions_executed);
}
