#include "../../include/ftci/instruction/branching.hpp"

void mz::ftci::instruction::branching::JNE::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) {
    const size_t offset = std::round(std::abs(opcodes[ps->pc++])); // allow only forward jumps as jumping backward requires enforcing instruction execution limits

    if (!ps->sr.condition_flag) {
        ps->pc += offset;
    }
}

void mz::ftci::instruction::branching::JE::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) {
    const size_t offset = std::round(std::abs(opcodes[ps->pc++])); // allow only forward jumps as jumping backward requires enforcing instruction execution limits

    if (ps->sr.condition_flag) {
        ps->pc += offset;
    }
}
