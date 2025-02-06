#include "../../../../../include/ftci/instruction/derived/dynamic/trigonometric/dstanh.hpp"

mz::ftci::instruction::DSTANH::DSTANH(const std::size_t max_ins): instruction(2), max_ins(max_ins) {}

void mz::ftci::instruction::DSTANH::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const std::size_t ins_count = std::max(static_cast<std::size_t>(std::abs(opcodes[0])) % (max_ins + 1), static_cast<std::size_t>(1));
    const std::size_t start_index = static_cast<std::size_t>(std::abs(opcodes[1]));
    const std::size_t end_index = start_index + ins_count;

    for (std::size_t i = start_index; i < end_index; ++i) {
        ps->_gpr[i] = torch::tanh(ps->_gpr[i]);
    }
}
