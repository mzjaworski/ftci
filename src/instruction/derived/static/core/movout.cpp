#include "../../../../../include/ftci/instruction/derived/static/core/movout.hpp"
constexpr std::size_t instruction_size = 2;

mz::ftci::instruction::MOVOUT::MOVOUT(const std::size_t ins_count): instruction(ins_count * instruction_size) {}

void mz::ftci::instruction::MOVOUT::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const std::size_t ins_count = this->opcode_budget() / instruction_size;
    for (std::size_t i = 0; i < ins_count; ++i) {
        const auto destination = opcodes[(i * instruction_size) + 0];
        const auto source = opcodes[(i * instruction_size) + 1];
        ps->_or[destination] = ps->_gpr[source];
    }
}

void mz::ftci::instruction::MOVOUT::update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const std::size_t ins_count = this->opcode_budget() / instruction_size;
    for (std::size_t i = 0; i < ins_count; ++i) {
        const auto destination = opcodes[(i * instruction_size) + 0];
        const auto source = opcodes[(i * instruction_size) + 1];
        ps->_or[destination].set_range(ps->_gpr[source].get_range());
    }
}

void mz::ftci::instruction::MOVOUT::update_statistics(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>&) {
    const std::size_t ins_count = this->opcode_budget() / instruction_size;
    ps->stats.increment(mz::ftci::interpreter::statistics::type::output_register_access, static_cast<double>(ins_count));
}
