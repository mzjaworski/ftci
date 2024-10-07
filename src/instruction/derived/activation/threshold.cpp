#include "../../../../include/ftci/instruction/derived/activation/threshold.hpp"

mz::ftci::instruction::THRESHOLD::THRESHOLD(const std::size_t ins_count): instruction(ins_count * 4) {}

void mz::ftci::instruction::THRESHOLD::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const auto destination = opcodes[0];
    const auto source = opcodes[1];
    const float threshold = opcodes[2];
    const float value = opcodes[3];
    ps->_gpr[destination] = torch::threshold(ps->_gpr[source], threshold, value);
}

void mz::ftci::instruction::THRESHOLD::update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const auto destination = opcodes[0];
    const auto source = opcodes[1];
    ps->_gpr[destination].set_range(ps->_gpr[source].get_range());
}
