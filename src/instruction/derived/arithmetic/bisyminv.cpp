#include "../../../../include/ftci/instruction/derived/arithmetic/bisyminv.hpp"

void mz::ftci::instruction::BISYMINV::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) {
    const auto destination = opcodes[ps->pc++];
    const auto source = opcodes[ps->pc++];

    const auto C = 1.0 / torch::log(torch::ones_like(ps->_gpr[source]) * 10.0);
    ps->_gpr[destination] = torch::sign(ps->_gpr[source]) * C * (-1.0 + torch::pow(torch::ones_like(ps->_gpr[source]) * 10.0, torch::abs(ps->_gpr[source])));
}
