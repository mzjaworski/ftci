#include "../../../../../include/ftci/instruction/derived/static/branch/jne.hpp"

void mz::ftci::instruction::JNE::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const size_t offset = std::round(std::abs(opcodes[0])); // allow only forward jumps as jumping backward requires enforcing instruction execution limits

    if (!ps->sr.condition_flag) {
        ps->pc += offset;
    }
}
