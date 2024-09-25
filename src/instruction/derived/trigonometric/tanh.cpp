#include "../../../../include/ftci/instruction/derived/trigonometric/tanh.hpp"

void mz::ftci::instruction::TANH::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) {
    const auto destination = opcodes[ps->pc++];
    const auto source = opcodes[ps->pc++];
    ps->_gpr[destination] = torch::tanh(ps->_gpr[source]);
}
