#include "../../../../include/ftci/instruction/derived/core/movin.hpp"
#include "../../../../include/ftci/utils/range.hpp"

mz::ftci::instruction::MOVIN::MOVIN(const std::size_t mov_count): instruction(mov_count * 3) {}

void mz::ftci::instruction::MOVIN::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    std::size_t mov_count = this->opcode_budget() / 3;
    for (std::size_t i = 0; i < mov_count; ++i) {
        const auto destination = opcodes[(i * 3) + 0];
        const auto source = opcodes[(i * 3) + 1];

        // fetch input matrix mapped to the specified index
        const torch::Tensor& input_matrix = ps->_ir[source];
        const auto input_shape = input_matrix.sizes();

        // handle various possible input shapes of the input register
        switch(input_shape.size()) {
            default: {
                // compute correct input line
                const auto size = input_shape[0];
                const long input_line = std::round(std::abs(opcodes[(i * 3) + 2]));
                ps->_gpr[destination] = input_matrix[input_line % size];
                break;
            }
            case 1: {
                // just store input matrix in the register
                ps->_gpr[destination] = input_matrix;
                break;
            }
        }
    }
}

void mz::ftci::instruction::MOVIN::update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    std::size_t mov_count = this->opcode_budget() / 3;
    for (std::size_t i = 0; i < mov_count; ++i) {
        const auto destination = opcodes[(i * 3) + 0];
        const auto source = opcodes[(i * 3) + 1];

        // fetch tensor shape
        const auto input_shape = ps->_ir[source].get_data().sizes();

        // handle various possible input shapes of the input register
        switch(input_shape.size()) {
            default: {
                // drop first dimension
                ps->_gpr[destination].set_range(mz::ftci::utils::range::squish_front<int64_t>(ps->_ir[source].get_range()));
                break;
            }
            case 1: {
                // store input matrix shape in the register
                ps->_gpr[destination].set_range(ps->_ir[source].get_range());
                break;
            }
        }
    }
}
