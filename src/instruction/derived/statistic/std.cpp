#include "../../../../include/ftci/instruction/derived/statistic/std.hpp"

void mz::ftci::instruction::STD::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) {
    const auto destination = opcodes[ps->pc++];
    const auto source = opcodes[ps->pc++];
    ps->_gpr[destination] = torch::ones_like(ps->_gpr[source]) * torch::std(ps->_gpr[source]);
}
