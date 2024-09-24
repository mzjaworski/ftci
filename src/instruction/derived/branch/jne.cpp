#include "../../../../include/ftci/instruction/derived/branch/jne.hpp"

void mz::ftci::instruction::JNE::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) {
    const size_t offset = std::round(std::abs(opcodes[ps->pc++])); // allow only forward jumps as jumping backward requires enforcing instruction execution limits

    if (!ps->sr.condition_flag) {
        ps->pc += offset;
    }
}
