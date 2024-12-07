#include "../../../../../include/ftci/instruction/derived/static/core/accin.hpp"
#include "../../../../../include/ftci/utils/range.hpp"
constexpr std::size_t instruction_size = 3;

mz::ftci::instruction::ACCIN::ACCIN(const std::size_t ins_count): instruction(ins_count * instruction_size) {}

void mz::ftci::instruction::ACCIN::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const std::size_t ins_count = this->opcode_budget() / instruction_size;
    for (std::size_t i = 0; i < ins_count; ++i) {
        const auto destination = opcodes[(i * instruction_size) + 0];
        const auto source = opcodes[(i * instruction_size) + 1];

        // fetch input matrix mapped to the specified index
        const torch::Tensor& input_matrix = ps->_ir[source];
        const auto input_shape = input_matrix.sizes();

        // handle various possible input shapes of the input register
        switch(input_shape.size()) {
            default: {
                // compute correct input line
                const auto size = input_shape[0];
                const long input_line = std::round(std::abs(opcodes[(i * instruction_size) + 2]));
                ps->_gpr[destination] = ps->_gpr[destination] + input_matrix[input_line % size];
                break;
            }
            case 1: {
                // just store input matrix in the register
                ps->_gpr[destination] = ps->_gpr[destination] + input_matrix;
                break;
            }
        }
    }
}

void mz::ftci::instruction::ACCIN::update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const std::size_t ins_count = this->opcode_budget() / instruction_size;
    for (std::size_t i = 0; i < ins_count; ++i) {
        const auto destination = opcodes[(i * instruction_size) + 0];
        const auto source = opcodes[(i * instruction_size) + 1];

        // fetch tensor shape
        const auto input_shape = ps->_ir[source].get_data().sizes();
        mz::ftci::storage::index_range input_range;

        // handle various possible input shapes of the input register
        switch(input_shape.size()) {
            default: {
                // drop first dimension
                input_range = mz::ftci::utils::range::squish_front<int64_t>(ps->_ir[source].get_range());
                break;
            }
            case 1: {
                // store input matrix shape in the register
                input_range = ps->_ir[source].get_range();
                break;
            }
        }

        ps->_gpr[destination].set_range(mz::ftci::utils::range::intersection<int64_t>({ps->_gpr[destination].get_range(), input_range}));
    }
}

void mz::ftci::instruction::ACCIN::update_statistics(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>&) {
    const std::size_t ins_count = this->opcode_budget() / instruction_size;
    ps->stats.increment(mz::ftci::interpreter::statistics::type::input_register_access, static_cast<double>(ins_count));
}
