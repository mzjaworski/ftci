#include "../../../../include/ftci/instruction/derived/arithmetic/bisymlog.hpp"

void mz::ftci::instruction::BISYMLOG::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const auto destination = opcodes[0];
    const auto source = opcodes[1];

    const auto C = 1.0 / torch::log(torch::ones_like(ps->_gpr[source]) * 10.0);
    ps->_gpr[destination] = torch::sign(ps->_gpr[source]) * torch::log10(1.0 + torch::abs(ps->_gpr[source] / C));
}

void mz::ftci::instruction::BISYMLOG::adjust_input_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const auto destination = opcodes[0];
    const auto source = opcodes[1];
    ps->_gpr[destination].set_range(ps->_gpr[source].get_range());
}
