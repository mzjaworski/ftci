#include "../../../../../include/ftci/instruction/derived/dynamic/activation/dheaviside.hpp"
constexpr std::size_t instruction_size = 3;

mz::ftci::instruction::DHEAVISIDE::DHEAVISIDE(const std::size_t max_ins): instruction(1 + (max_ins * instruction_size)), max_ins(max_ins) {}

void mz::ftci::instruction::DHEAVISIDE::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const std::size_t ins_count = std::max(static_cast<std::size_t>(std::abs(opcodes[0])) % (max_ins + 1), static_cast<std::size_t>(1));
    for (std::size_t i = 0; i < ins_count; ++i) {
        const auto destination = opcodes[1 + (i * instruction_size) + 0];
        const auto source = opcodes[1 + (i * instruction_size) + 1];
        ps->_gpr[destination] = torch::heaviside(ps->_gpr[source], torch::full_like(ps->_gpr[source], opcodes[1 + (i * instruction_size) + 2]));
    }
}

void mz::ftci::instruction::DHEAVISIDE::update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const std::size_t ins_count = std::max(static_cast<std::size_t>(std::abs(opcodes[0])) % (max_ins + 1), static_cast<std::size_t>(1));
    for (std::size_t i = 0; i < ins_count; ++i) {
        const auto destination = opcodes[1 + (i * instruction_size) + 0];
        const auto source = opcodes[1 + (i * instruction_size) + 1];
        ps->_gpr[destination].set_range(ps->_gpr[source].get_range());
    }
}
