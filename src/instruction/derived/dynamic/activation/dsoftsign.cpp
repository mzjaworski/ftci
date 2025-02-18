#include "../../../../../include/ftci/instruction/derived/dynamic/activation/dsoftsign.hpp"
constexpr std::size_t instruction_size = 2;

mz::ftci::instruction::DSOFTSIGN::DSOFTSIGN(const std::size_t max_ins): instruction(1 + (max_ins * instruction_size)), max_ins(max_ins) {}

void mz::ftci::instruction::DSOFTSIGN::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const std::size_t ins_count = std::max(static_cast<std::size_t>(std::abs(opcodes[0])) % (max_ins + 1), static_cast<std::size_t>(1));
    for (std::size_t i = 0; i < ins_count; ++i) {
        const auto destination = opcodes[1 + (i * instruction_size) + 0];
        const auto source = opcodes[1 + (i * instruction_size) + 1];
        ps->_gpr[destination] = torch::nn::functional::softsign(ps->_gpr[source]);
    }
}

void mz::ftci::instruction::DSOFTSIGN::update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const std::size_t ins_count = std::max(static_cast<std::size_t>(std::abs(opcodes[0])) % (max_ins + 1), static_cast<std::size_t>(1));
    for (std::size_t i = 0; i < ins_count; ++i) {
        const auto destination = opcodes[1 + (i * instruction_size) + 0];
        const auto source = opcodes[1 + (i * instruction_size) + 1];
        ps->_gpr[destination].set_range(ps->_gpr[source].get_range());
    }
}
