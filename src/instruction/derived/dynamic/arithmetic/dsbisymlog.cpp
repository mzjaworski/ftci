#include "../../../../../include/ftci/instruction/derived/dynamic/arithmetic/dsbisymlog.hpp"

mz::ftci::instruction::DSBISYMLOG::DSBISYMLOG(const std::size_t max_ins): instruction(2), max_ins(max_ins) {}

void mz::ftci::instruction::DSBISYMLOG::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const std::size_t ins_count = std::max(static_cast<std::size_t>(std::abs(opcodes[0])) % (max_ins + 1), static_cast<std::size_t>(1));
    const std::size_t start_index = static_cast<std::size_t>(std::abs(opcodes[1]));
    const std::size_t end_index = start_index + ins_count;

    for (std::size_t i = start_index; i < end_index; ++i) {
        const auto C = 1.0 / torch::log(torch::ones_like(ps->_gpr[i]) * 10.0);
        ps->_gpr[i] = torch::sign(ps->_gpr[i]) * torch::log10(1.0 + torch::abs(ps->_gpr[i] / C));
    }
}
