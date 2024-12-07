#include "../../../../../include/ftci/instruction/derived/dynamic/core/daccout.hpp"
#include "../../../../../include/ftci/utils/range.hpp"
constexpr std::size_t instruction_size = 2;

mz::ftci::instruction::DACCOUT::DACCOUT(const std::size_t max_ins): instruction(1 + (max_ins * instruction_size)), max_ins(max_ins) {}

void mz::ftci::instruction::DACCOUT::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const std::size_t ins_count = std::max(static_cast<std::size_t>(std::abs(opcodes[0])) % (max_ins + 1), static_cast<std::size_t>(1));
    for (std::size_t i = 0; i < ins_count; ++i) {
        const auto destination = opcodes[1 + (i * instruction_size) + 0];
        const auto source = opcodes[1 + (i * instruction_size) + 1];
        ps->_or[destination] = ps->_or[destination] + static_cast<torch::Tensor>(ps->_gpr[source]);
    }
}

void mz::ftci::instruction::DACCOUT::update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const std::size_t ins_count = std::max(static_cast<std::size_t>(std::abs(opcodes[0])) % (max_ins + 1), static_cast<std::size_t>(1));
    for (std::size_t i = 0; i < ins_count; ++i) {
        const auto destination = opcodes[1 + (i * instruction_size) + 0];
        const auto source = opcodes[1 + (i * instruction_size) + 1];
        ps->_or[destination].set_range(mz::ftci::utils::range::intersection<int64_t>({ps->_or[destination].get_range(), ps->_gpr[source].get_range()}));
    }
}

void mz::ftci::instruction::DACCOUT::update_statistics(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const std::size_t ins_count = std::max(static_cast<std::size_t>(std::abs(opcodes[0])) % (max_ins + 1), static_cast<std::size_t>(1));
    ps->stats.increment(mz::ftci::interpreter::statistics::type::output_register_access, static_cast<double>(ins_count));
}
