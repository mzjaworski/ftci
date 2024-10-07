#include "../../../../include/ftci/instruction/derived/arithmetic/bisyminv.hpp"
constexpr std::size_t instruction_size = 2;

mz::ftci::instruction::BISYMINV::BISYMINV(const std::size_t ins_count): instruction(ins_count * instruction_size) {}

void mz::ftci::instruction::BISYMINV::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const auto destination = opcodes[0];
    const auto source = opcodes[1];

    const auto C = 1.0 / torch::log(torch::ones_like(ps->_gpr[source]) * 10.0);
    ps->_gpr[destination] = torch::sign(ps->_gpr[source]) * C * (-1.0 + torch::pow(torch::ones_like(ps->_gpr[source]) * 10.0, torch::abs(ps->_gpr[source])));
}

void mz::ftci::instruction::BISYMINV::update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const auto destination = opcodes[0];
    const auto source = opcodes[1];
    ps->_gpr[destination].set_range(ps->_gpr[source].get_range());
}
