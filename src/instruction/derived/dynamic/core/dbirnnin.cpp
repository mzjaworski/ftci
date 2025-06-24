#include "../../../../../include/ftci/instruction/derived/dynamic/core/dbirnnin.hpp"
#include "../../../../../include/ftci/utils/range.hpp"
#include <torch/torch.h>

mz::ftci::instruction::DBIRNNIN::DBIRNNIN(const std::size_t max_in_reg_1, const std::size_t max_in_reg_2, const std::size_t max_out_reg, const std::size_t max_history, const std::size_t max_layers, const std::size_t max_batch_size):
    instruction(max_in_reg_1 + max_in_reg_2 + max_out_reg + 6), max_in_reg_1(max_in_reg_1), max_in_reg_2(max_in_reg_2), max_out_reg(max_out_reg), max_history(std::max(max_history, static_cast<std::size_t>(1))),
    max_layers(std::max(max_layers, static_cast<std::size_t>(1))), max_batch_size(std::max(max_batch_size, static_cast<std::size_t>(1))) {}

void mz::ftci::instruction::DBIRNNIN::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {

    // compute parameters
    const std::size_t in_reg_1 = std::max(static_cast<std::size_t>(std::abs(opcodes[0])) % (max_in_reg_1 + 1), static_cast<std::size_t>(0));
    const std::size_t in_reg_2 = std::max(static_cast<std::size_t>(std::abs(opcodes[1])) % (max_in_reg_2 + 1), static_cast<std::size_t>(0));
    const std::size_t out_reg = std::max(static_cast<std::size_t>(std::abs(opcodes[2])) % (max_out_reg + 1), static_cast<std::size_t>(1));
    const std::size_t history_size = std::max(static_cast<std::size_t>(std::abs(opcodes[3])) % (max_history + 1), static_cast<std::size_t>(1));
    const std::size_t layer_count = std::max(static_cast<std::size_t>(std::abs(opcodes[4])) % (max_layers + 1), static_cast<std::size_t>(1));

    // early return if there are no input nodes
    if (in_reg_1 + in_reg_2 == 0) return;

    // retrieve memory
    const torch::Tensor memory = ps->_dst[opcodes[5]];

    // assemble data tensor
    std::vector<torch::Tensor> data; data.reserve(in_reg_1 + in_reg_2);

    for (std::size_t i = 0; i < in_reg_1; ++i) {
        const auto source = opcodes[6 + out_reg + in_reg_2 + i];
        data.push_back(ps->_ir[source].get_data());
    }

    for (std::size_t i = 0; i < in_reg_2; ++i) {
        const auto source = opcodes[6 + out_reg + i];
        data.push_back(ps->_gpr[source].get_data());
    }

    torch::Tensor data_tensor = torch::stack(data);
    data_tensor = torch::nn::functional::pad(data_tensor, torch::nn::functional::PadFuncOptions({static_cast<long>(history_size - 1), 0}));
    data_tensor = data_tensor.transpose(0, 1).unfold(0, static_cast<int64_t>(history_size), 1).transpose(1, 2);

    // spawn LSTM module
    torch::nn::RNN rnn = torch::nn::RNN(torch::nn::RNNOptions(static_cast<int64_t>(in_reg_1 + in_reg_2), static_cast<int64_t>(out_reg)).num_layers(static_cast<int64_t>(layer_count)).batch_first(true).dropout(0.0));

    // move it to correct device and ensure it has correct type
    rnn->to(data_tensor.scalar_type());
    rnn->to(memory.device());

    // manually override weights and biases for each layer
    torch::OrderedDict<std::string, torch::Tensor> parameters = rnn->named_parameters();
    int64_t offset = 0;

    for (std::size_t i = 0; i < layer_count; ++i) {
        const int64_t input_dim = static_cast<int64_t>((i == 0) ? (in_reg_1 + in_reg_2) : out_reg);

        torch::Tensor w_ih = memory.narrow(0, offset, static_cast<int64_t>(out_reg * input_dim)).view({static_cast<int64_t>(out_reg), input_dim});
        offset += static_cast<int64_t>(out_reg * input_dim);

        torch::Tensor w_hh = memory.narrow(0, offset, static_cast<int64_t>(out_reg * out_reg)).view({static_cast<int64_t>(out_reg), static_cast<int64_t>(out_reg)});
        offset += static_cast<int64_t>(out_reg * out_reg);

        torch::Tensor b_ih = memory.narrow(0, offset, static_cast<int64_t>(out_reg));
        offset += static_cast<int64_t>(out_reg);

        torch::Tensor b_hh = memory.narrow(0, offset, static_cast<int64_t>(out_reg));
        offset += static_cast<int64_t>(out_reg);

        parameters[std::format("weight_ih_l{}", i)].data().copy_(w_ih);
        parameters[std::format("weight_hh_l{}", i)].data().copy_(w_hh);
        parameters[std::format("bias_ih_l{}", i)].data().copy_(b_ih);
        parameters[std::format("bias_hh_l{}", i)].data().copy_(b_hh);
    }

    // force parameters to reside in contiguous memory
    rnn->to(data_tensor.device());
    // rnn->flatten_parameters(); for now its not needed!

    torch::Tensor final;
    {
        const std::size_t entry_count = static_cast<std::size_t>(data_tensor.size(0));
        std::vector<torch::Tensor> outputs; outputs.reserve(std::ceil(static_cast<double>(entry_count) / static_cast<double>(max_batch_size)));

        for (std::size_t i = 0; i < entry_count; i += max_batch_size) {
            const std::size_t batch_size = std::min(max_batch_size, entry_count - i);
            torch::Tensor batch = data_tensor.narrow(0, static_cast<int64_t>(i),  static_cast<int64_t>(batch_size));

            torch::Tensor state = torch::zeros({rnn->options.num_layers(), static_cast<int64_t>(batch_size), rnn->options.hidden_size()}, at::TensorOptions().dtype(data_tensor.dtype()).device(data_tensor.device()));

            torch::Tensor batch_output;
            std::tie(batch_output, std::ignore) = rnn->forward(batch, state);
            outputs.push_back(batch_output.index({torch::indexing::Slice(), -1}));
        }

        final = torch::cat(outputs, 0).transpose(0, 1);
    }

    // write data back
    for (std::size_t i = 0; i < out_reg; ++i)
        ps->_gpr[opcodes[6 + i]].set_data(final[static_cast<long>(i)]);
}

void mz::ftci::instruction::DBIRNNIN::update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {

    // compute parameters
    const std::size_t in_reg_1 = std::max(static_cast<std::size_t>(std::abs(opcodes[0])) % (max_in_reg_1 + 1), static_cast<std::size_t>(0));
    const std::size_t in_reg_2 = std::max(static_cast<std::size_t>(std::abs(opcodes[1])) % (max_in_reg_2 + 1), static_cast<std::size_t>(0));
    const std::size_t out_reg = std::max(static_cast<std::size_t>(std::abs(opcodes[2])) % (max_out_reg + 1), static_cast<std::size_t>(1));
    const std::size_t history_size = std::max(static_cast<std::size_t>(std::abs(opcodes[3])) % (max_history + 1), static_cast<std::size_t>(1));

    // early return if there are no input nodes
    if (in_reg_1 + in_reg_2 == 0) return;

    std::vector<std::tuple<std::vector<int64_t>, std::vector<int64_t>>> ranges;
    ranges.reserve(in_reg_1 + in_reg_2);

    for (std::size_t i = 0; i < in_reg_1; ++i) {
        const auto source = opcodes[6 + out_reg + in_reg_2 + i];
        ranges.push_back(ps->_ir[source].get_range());
    }

    for (std::size_t i = 0; i < in_reg_2; ++i) {
        const auto source = opcodes[6 + out_reg + i];
        ranges.push_back(ps->_gpr[source].get_range());
    }

    // compute range intersection
    storage::index_range intersection = mz::ftci::utils::range::intersection(ranges);

    std::vector<int64_t> lower_bound = std::vector<int64_t>(intersection.lb().size(), 0.0);
    std::vector<int64_t> upper_bound = std::vector<int64_t>(intersection.ub().size(), 0.0);
    lower_bound.back() += static_cast<int64_t>(history_size - 1);

    intersection = intersection + storage::index_range(lower_bound, upper_bound);

    for (std::size_t i = 0; i < out_reg; ++i) {
        const auto destination = opcodes[6 + i];
        ps->_gpr[destination].set_range(intersection);
    }
}

void mz::ftci::instruction::DBIRNNIN::update_statistics(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const std::size_t in_reg_1 = std::max(static_cast<std::size_t>(std::abs(opcodes[0])) % (max_in_reg_1 + 1), static_cast<std::size_t>(0));
    const std::size_t in_reg_2 = std::max(static_cast<std::size_t>(std::abs(opcodes[1])) % (max_in_reg_2 + 1), static_cast<std::size_t>(0));
    const std::size_t out_reg = std::max(static_cast<std::size_t>(std::abs(opcodes[2])) % (max_out_reg + 1), static_cast<std::size_t>(1));
    const std::size_t layer_count = std::max(static_cast<std::size_t>(std::abs(opcodes[4])) % (max_layers + 1), static_cast<std::size_t>(1));

    const std::size_t total_memory = ((out_reg * (in_reg_1 + in_reg_2)) + (out_reg * out_reg) + (2 * out_reg))
        + (layer_count - 1) * (2 * (out_reg * out_reg) + (2 * out_reg));

    // early return if there are no input nodes
    if (in_reg_1 + in_reg_2 == 0) return;

    ps->stats.increment(mz::ftci::interpreter::statistics::type::input_register_access, static_cast<double>(in_reg_1));
    ps->stats.increment(mz::ftci::interpreter::statistics::type::external_memory_access, static_cast<double>(total_memory));
}

std::size_t mz::ftci::instruction::DBIRNNIN::memory_budget() const {
    return ((max_out_reg * (max_in_reg_1 + max_in_reg_2)) + (max_out_reg * max_out_reg) + (2 * max_out_reg))
        + (max_layers - 1) * (2 * (max_out_reg * max_out_reg) + (2 * max_out_reg));
}
