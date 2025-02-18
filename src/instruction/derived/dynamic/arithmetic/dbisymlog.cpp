#include "../../../../../include/ftci/instruction/derived/dynamic/arithmetic/dbisymlog.hpp"
constexpr std::size_t instruction_size = 2;

mz::ftci::instruction::DBISYMLOG::DBISYMLOG(const std::size_t max_ins): instruction(1 + (max_ins * instruction_size)), max_ins(max_ins) {}

void mz::ftci::instruction::DBISYMLOG::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const std::size_t ins_count = std::max(static_cast<std::size_t>(std::abs(opcodes[0])) % (max_ins + 1), static_cast<std::size_t>(1));
    for (std::size_t i = 0; i < ins_count; ++i) {
        const auto destination = opcodes[1 + (i * instruction_size) + 0];
        const auto source = opcodes[1 + (i * instruction_size) + 1];
        const auto C = 1.0 / torch::log(torch::ones_like(ps->_gpr[source]) * 10.0);
        ps->_gpr[destination] = torch::sign(ps->_gpr[source]) * torch::log10(1.0 + torch::abs(ps->_gpr[source] / C));
    }
}

void mz::ftci::instruction::DBISYMLOG::update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const std::size_t ins_count = std::max(static_cast<std::size_t>(std::abs(opcodes[0])) % (max_ins + 1), static_cast<std::size_t>(1));
    for (std::size_t i = 0; i < ins_count; ++i) {
        const auto destination = opcodes[1 + (i * instruction_size) + 0];
        const auto source = opcodes[1 + (i * instruction_size) + 1];
        ps->_gpr[destination].set_range(ps->_gpr[source].get_range());
    }
}
