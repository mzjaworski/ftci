#include "../../../../include/ftci/instruction/derived/trigonometric/tan.hpp"

void mz::ftci::instruction::TAN::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) {
    const auto destination = opcodes[ps->pc++];
    const auto source = opcodes[ps->pc++];
    ps->_gpr[destination] = torch::tan(ps->_gpr[source]);
}
