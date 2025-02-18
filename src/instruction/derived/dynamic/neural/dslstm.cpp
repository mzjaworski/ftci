#include "../../../../../include/ftci/instruction/derived/dynamic/neural/dslstm.hpp"
#include "../../../../../include/ftci/utils/range.hpp"
#include <torch/torch.h>

mz::ftci::instruction::DSLSTM::DSLSTM(const std::size_t max_in_reg, const std::size_t max_out_reg, const std::size_t max_history, const std::size_t max_layers, const std::size_t max_batch_size):
    instruction(7), max_in_reg(max_in_reg), max_out_reg(max_out_reg), max_history(std::max(max_history, static_cast<std::size_t>(1))),
    max_layers(std::max(max_layers, static_cast<std::size_t>(1))), max_batch_size(std::max(max_batch_size, static_cast<std::size_t>(1))) {}

void mz::ftci::instruction::DSLSTM::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {

    // compute parameters
    const std::size_t in_reg = std::max(static_cast<std::size_t>(std::abs(opcodes[0])) % (max_in_reg + 1), static_cast<std::size_t>(1));
    const std::size_t in_reg_start = static_cast<std::size_t>(std::abs(opcodes[1]));
    const std::size_t in_reg_end = in_reg_start + in_reg;

    const std::size_t out_reg = std::max(static_cast<std::size_t>(std::abs(opcodes[2])) % (max_out_reg + 1), static_cast<std::size_t>(1));
    const std::size_t out_reg_start = static_cast<std::size_t>(std::abs(opcodes[3]));

    const std::size_t history_size = std::max(static_cast<std::size_t>(std::abs(opcodes[4])) % (max_history + 1), static_cast<std::size_t>(1));
    const std::size_t layer_count = std::max(static_cast<std::size_t>(std::abs(opcodes[5])) % (max_layers + 1), static_cast<std::size_t>(1));

    // retrieve memory
    const torch::Tensor memory = ps->_dst[opcodes[6]];

    // assemble data tensor
    std::vector<torch::Tensor> data; data.reserve(in_reg);

    for (std::size_t i = in_reg_start; i < in_reg_end; ++i)
        data.push_back(ps->_gpr[i].get_data());

    torch::Tensor data_tensor = torch::stack(data);
    data_tensor = torch::nn::functional::pad(data_tensor, torch::nn::functional::PadFuncOptions({static_cast<long>(history_size - 1), 0}));
    data_tensor = data_tensor.transpose(0, 1).unfold(0, static_cast<int64_t>(history_size), 1).transpose(1, 2);

    // spawn LSTM module
    torch::nn::LSTM lstm = torch::nn::LSTM(torch::nn::LSTMOptions(static_cast<int64_t>(in_reg), static_cast<int64_t>(out_reg)).num_layers(static_cast<int64_t>(layer_count)).batch_first(true).dropout(0.0));

    // move it to correct device and ensure it has correct type
    lstm->to(data_tensor.scalar_type());
    lstm->to(memory.device());

    // manually override weights and biases for each layer
    torch::OrderedDict<std::string, torch::Tensor> parameters = lstm->named_parameters();
    int64_t offset = 0;

    for (std::size_t i = 0; i < layer_count; ++i) {
        const int64_t input_dim = static_cast<int64_t>((i == 0) ? in_reg : out_reg);

        torch::Tensor w_ih = memory.narrow(0, offset, static_cast<int64_t>(4 * out_reg * input_dim)).view({static_cast<int64_t>(4 * out_reg), input_dim});
        offset += static_cast<int64_t>(4 * out_reg * input_dim);

        torch::Tensor w_hh = memory.narrow(0, offset, static_cast<int64_t>(4 * out_reg * out_reg)).view({static_cast<int64_t>(4 * out_reg), static_cast<int64_t>(out_reg)});
        offset += static_cast<int64_t>(4 * out_reg * out_reg);

        torch::Tensor b_ih = memory.narrow(0, offset, static_cast<int64_t>(4 * out_reg));
        offset += static_cast<int64_t>(4 * out_reg);

        torch::Tensor b_hh = memory.narrow(0, offset, static_cast<int64_t>(4 * out_reg));
        offset += static_cast<int64_t>(4 * out_reg);

        parameters[std::format("weight_ih_l{}", i)].data().copy_(w_ih);
        parameters[std::format("weight_hh_l{}", i)].data().copy_(w_hh);
        parameters[std::format("bias_ih_l{}", i)].data().copy_(b_ih);
        parameters[std::format("bias_hh_l{}", i)].data().copy_(b_hh);
    }

    // force parameters to reside in contiguous memory
    lstm->to(data_tensor.device());
    // lstm->flatten_parameters(); for now its not needed!

    torch::Tensor final;
    {
        const std::size_t entry_count = static_cast<std::size_t>(data_tensor.size(0));
        std::vector<torch::Tensor> outputs; outputs.reserve(std::ceil(static_cast<double>(entry_count) / static_cast<double>(max_batch_size)));

        for (std::size_t i = 0; i < entry_count; i += max_batch_size) {
            const std::size_t batch_size = std::min(max_batch_size, entry_count - i);
            torch::Tensor batch = data_tensor.narrow(0, static_cast<int64_t>(i),  static_cast<int64_t>(batch_size));

            torch::Tensor h = torch::zeros({lstm->options.num_layers(), static_cast<int64_t>(batch_size), lstm->options.hidden_size()}, at::TensorOptions().dtype(data_tensor.dtype()).device(data_tensor.device()));
            torch::Tensor c = torch::zeros({lstm->options.num_layers(), static_cast<int64_t>(batch_size), lstm->options.hidden_size()}, at::TensorOptions().dtype(data_tensor.dtype()).device(data_tensor.device()));

            torch::Tensor batch_output;
            std::tie(batch_output, std::ignore) = lstm->forward(batch, std::make_tuple(h, c));
            outputs.push_back(batch_output.index({torch::indexing::Slice(), -1}));
        }

        final = torch::cat(outputs, 0).transpose(0, 1);
    }

    // write data back
    for (std::size_t i = 0; i < out_reg; ++i)
        ps->_gpr[out_reg_start + i].set_data(final[static_cast<long>(i)]);
}

void mz::ftci::instruction::DSLSTM::update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {

    // compute parameters
    const std::size_t in_reg = std::max(static_cast<std::size_t>(std::abs(opcodes[0])) % (max_in_reg + 1), static_cast<std::size_t>(1));
    const std::size_t in_reg_start = static_cast<std::size_t>(std::abs(opcodes[1]));
    const std::size_t in_reg_end = in_reg_start + in_reg;

    const std::size_t out_reg = std::max(static_cast<std::size_t>(std::abs(opcodes[2])) % (max_out_reg + 1), static_cast<std::size_t>(1));
    const std::size_t out_reg_start = static_cast<std::size_t>(std::abs(opcodes[3]));

    const std::size_t history_size = std::max(static_cast<std::size_t>(std::abs(opcodes[4])) % (max_history + 1), static_cast<std::size_t>(1));

    std::vector<std::tuple<std::vector<int64_t>, std::vector<int64_t>>> ranges;
    ranges.reserve(in_reg);

    for (std::size_t i = in_reg_start; i < in_reg_end; ++i)
        ranges.push_back(ps->_gpr[i].get_range());

    // compute range intersection
    storage::index_range intersection = mz::ftci::utils::range::intersection(ranges);

    std::vector<int64_t> lower_bound = std::vector<int64_t>(intersection.lb().size(), 0.0);
    std::vector<int64_t> upper_bound = std::vector<int64_t>(intersection.ub().size(), 0.0);
    lower_bound.back() += static_cast<int64_t>(history_size - 1);

    intersection = intersection + storage::index_range(lower_bound, upper_bound);

    for (std::size_t i = 0; i < out_reg; ++i)
        ps->_gpr[out_reg_start + i].set_range(intersection);
}

void mz::ftci::instruction::DSLSTM::update_statistics(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const std::size_t in_reg = std::max(static_cast<std::size_t>(std::abs(opcodes[0])) % (max_in_reg + 1), static_cast<std::size_t>(1));
    const std::size_t out_reg = std::max(static_cast<std::size_t>(std::abs(opcodes[2])) % (max_out_reg + 1), static_cast<std::size_t>(1));
    const std::size_t layer_count = std::max(static_cast<std::size_t>(std::abs(opcodes[5])) % (max_layers + 1), static_cast<std::size_t>(1));

    const std::size_t total_memory = ((4 * out_reg * in_reg) + (4 * out_reg * out_reg) + 2 * (4 * out_reg))
        + ((layer_count - 1) * (2 * (4 * out_reg * out_reg) + 2 * (4 * out_reg)));

    ps->stats.increment(mz::ftci::interpreter::statistics::type::external_memory_access, static_cast<double>(total_memory));
}

std::size_t mz::ftci::instruction::DSLSTM::memory_budget() const {
    return ((4 * max_out_reg * max_in_reg) + (4 * max_out_reg * max_out_reg) + 2 * (4 * max_out_reg))
        + ((max_layers - 1) * (2 * (4 * max_out_reg * max_out_reg) + 2 * (4 * max_out_reg)));
}
