#include "../../../../../include/ftci/instruction/derived/static/activation/gelu.hpp"
constexpr std::size_t instruction_size = 3;

mz::ftci::instruction::GELU::GELU(const std::size_t ins_count): instruction(ins_count * instruction_size) {}

void mz::ftci::instruction::GELU::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const std::size_t ins_count = this->opcode_budget() / instruction_size;
    for (std::size_t i = 0; i < ins_count; ++i) {
        const auto destination = opcodes[(i * instruction_size) + 0];
        const auto source = opcodes[(i * instruction_size) + 1];
        const std::string& approximate = [&]() -> std::string {
            const int value = static_cast<int>(std::round(std::abs(opcodes[(i * instruction_size) + 2]))) % 2;
            return value == 0 ? "none" : "tanh";
        }();
        ps->_gpr[destination] = torch::gelu(ps->_gpr[source], approximate);
    }
}

void mz::ftci::instruction::GELU::update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const std::size_t ins_count = this->opcode_budget() / instruction_size;
    for (std::size_t i = 0; i < ins_count; ++i) {
        const auto destination = opcodes[(i * instruction_size) + 0];
        const auto source = opcodes[(i * instruction_size) + 1];
        ps->_gpr[destination].set_range(ps->_gpr[source].get_range());
    }
}
