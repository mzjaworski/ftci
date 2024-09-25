#include "../../../../include/ftci/instruction/derived/arithmetic/log10.hpp"

void mz::ftci::instruction::LOG10::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) {
    const auto destination = opcodes[ps->pc++];
    const auto source = opcodes[ps->pc++];
    ps->_gpr[destination] = torch::log10(ps->_gpr[source]);
}
