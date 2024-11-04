#include "../../../../include/ftci/instruction/derived/neural/recurrent.hpp"
#include "../../../../include/ftci/utils/range.hpp"

mz::ftci::instruction::RECURRENT::RECURRENT(const std::size_t in_reg, const std::size_t out_reg, const std::size_t max_history, const std::size_t max_layers) :
    instruction(in_reg + out_reg + 2), in_reg(in_reg), out_reg(out_reg), max_history(std::max(max_history, static_cast<std::size_t>(1))), max_layers(std::max(max_layers, static_cast<std::size_t>(1))) {}

void mz::ftci::instruction::RECURRENT::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {

    // compute history size and layer count
    const std::size_t history_size = std::max(static_cast<std::size_t>(opcodes[0]) % (max_history + 1), static_cast<std::size_t>(1));
    const std::size_t layer_count = std::max(static_cast<std::size_t>(opcodes[1]) % (max_layers + 1), static_cast<std::size_t>(1));

    //
    //
    // // Define LSTM input and hidden dimensions
    // const std::size_t input_size = in_reg;
    //
    // // Extract weights and parameters of the LSTM
    // const torch::Tensor memory = ps->_dst.get_data().index({static_cast<long>(static_cast<std::size_t>(ps->ic) - 1), torch::indexing::Slice()});
    // const std::size_t weights_end = (4 * hidden_size * (input_size + hidden_size));
    //
    // const torch::Tensor weights = memory.slice(0, 0, weights_end).view({4 * hidden_size, input_size + hidden_size});
    // const torch::Tensor bias = memory.slice(0, weights_end, weights_end + (4 * hidden_size));
    //
    // // Assemble data tensor
    // std::vector<torch::Tensor> data;
    // data.reserve(in_reg);
    // for (std::size_t i = 0; i < in_reg; ++i)
    //     data.push_back(ps->_gpr[opcodes[out_reg + i + 2]].get_data());
    // torch::Tensor data_tensor = torch::stack(data).unsqueeze_(0);  // shape: [1, seq_len, in_reg]
    //
    // // Initialize hidden and cell states for LSTM
    // torch::Tensor h_t = torch::zeros({1, 1, static_cast<long>(hidden_size)});
    // torch::Tensor c_t = torch::zeros({1, 1, static_cast<long>(hidden_size)});
    //
    // // LSTM forward pass
    // auto lstm_output = torch::lstm(data_tensor, std::make_tuple(h_t, c_t), weights, bias);
    // torch::Tensor output_tensor = std::get<0>(lstm_output).squeeze_(0); // Remove batch dimension
    //
    // // Write data back into correct registers
    // for (std::size_t i = 0; i < out_reg; ++i)
    //     ps->_gpr[opcodes[i + 2]].set_data(output_tensor[static_cast<long>(i)]);
}

void mz::ftci::instruction::RECURRENT::update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    std::vector<std::tuple<std::vector<int64_t>, std::vector<int64_t>>> ranges;
    ranges.reserve(in_reg);

    // retrieve history size
    const std::size_t history_size = std::max(static_cast<std::size_t>(opcodes[0]) % (max_history + 1), static_cast<std::size_t>(1));

    for (std::size_t i = 0; i < in_reg; ++i) {
        const storage::index_range& valid_range = ps->_gpr[opcodes[out_reg + i + 2]].get_range();

        // displace first valid entry
        std::vector<int64_t> lower_bound = std::vector<int64_t>(valid_range.lb().size(), 0.0);
        std::vector<int64_t> upper_bound = std::vector<int64_t>(valid_range.lb().size(), 0.0);
        lower_bound.back() += static_cast<int64_t>(history_size);

        ranges.push_back(valid_range + storage::index_range(lower_bound, upper_bound));
    }

    // compute range intersection
    storage::index_range intersection = mz::ftci::utils::range::intersection(ranges);

    for (std::size_t i = 0; i < out_reg; ++i)
        ps->_gpr[opcodes[i + 2]].set_range(intersection);
}

std::size_t mz::ftci::instruction::RECURRENT::memory_budget() const {
    return (in_reg * out_reg) + ((max_layers - 1) * out_reg * out_reg) + (max_layers * out_reg);
}
