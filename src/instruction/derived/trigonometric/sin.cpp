#include "../../../../include/ftci/instruction/derived/trigonometric/sin.hpp"

void mz::ftci::instruction::SIN::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) {
    const auto destination = opcodes[ps->pc++];
    const auto source = opcodes[ps->pc++];
    ps->_gpr[destination] = torch::sin(ps->_gpr[source]);
}
