#!/usr/bin/env python3
"""
Run PPAPlace-CoOpt: DREAMPlace mixed-size placement with the surrogate term.

DREAMPlace runs unchanged from a JSON configuration, normally the mixed.json
written by scripts/place.py. After DREAMPlace has computed the wirelength and
density gradient of a step, and before its preconditioner, the gradient
returned by ppaplace.coopt.PPACoObjective is added. The surrogate works on
component centres normalized to [-1, 1]; DREAMPlace's scaled lower-left
coordinates are converted to them, and the surrogate gradient is mapped back
by the chain rule to movable nodes. The step counter t counts optimizer
steps over the whole run and does not reset between placement stages. The
class applies the schedule: no term until t > warmup, a linear ramp to
lambda at t = total, and one surrogate evaluation every eval_every steps.
Between two evaluations the last returned gradient is held. DREAMPlace's
stopping criterion is unchanged, so a run can end before t = total with the
weight below lambda. Macros of the result are legalized; standard cells stay
where the co-optimized run put them.

--weight_mode eq9       adds lambda * d(WNS^ + TNS^)/dx as written. The
                        surrogate output is a normalized score while
                        DREAMPlace's wirelength is a sum over all nets, so
                        with lambda = 0.01 this term is many orders of
                        magnitude below the wirelength gradient.
--weight_mode relative  reads lambda the way DREAMPlace reads its density
                        weight, relative to the wirelength gradient. The
                        surrogate gradient is multiplied by
                        |grad WL|_1 / |grad (WNS^ + TNS^)|_1, measured at the
                        first surrogate evaluation and kept fixed afterwards.

Every surrogate evaluation appends both gradient norms to the trace, so the
size of the term can be read from the run itself. --control measures the
term and adds nothing; it gives the run-to-run reference of the same
configuration.

The integration is written against DREAMPlace commit
c022df96e4ae62962966d0b33ae81c4782363395.

Usage:
    python scripts/coopt.py \
        --checkpoint checkpoints/ppaplace.pt \
        --circuit_dir /path/to/ChiPBench/dataset/data/swerv_wrapper \
        --dreamplace_dir /path/to/DREAMPlace/install \
        --config results/swerv_wrapper/default/mixed.json \
        --output_dir results/swerv_wrapper/coopt --weight_mode relative
"""

import argparse
import json
import logging
import os
import sys
import time

import numpy as np
import torch

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, REPO)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--circuit_dir', required=True,
                        help='ChiPBench circuit data dir (with lef/ and def/)')
    parser.add_argument('--dreamplace_dir', required=True,
                        help='Path to DREAMPlace install directory')
    parser.add_argument('--config', required=True,
                        help='DREAMPlace JSON of the mixed-size pass')
    parser.add_argument('--output_dir', required=True)
    parser.add_argument('--weight_mode', choices=['eq9', 'relative'], required=True)
    parser.add_argument('--warmup', type=int, default=200)
    parser.add_argument('--total', type=int, default=1000)
    parser.add_argument('--lam', type=float, default=0.01)
    parser.add_argument('--eval_every', type=int, default=10)
    parser.add_argument('--control', action='store_true',
                        help='Measure the surrogate term without adding it')
    args = parser.parse_args()

    from ppaplace.checkpoint import load_predictor
    from ppaplace.coopt import PPACoObjective
    from ppaplace.data import load_chipbench_circuit, parse_placement_state
    from ppaplace.legalize import legalize_dreamplace_output
    from scripts.generate_data import find_gp_def

    out = os.path.abspath(os.path.expanduser(args.output_dir))
    os.makedirs(out, exist_ok=True)
    final = os.path.join(out, 'placement.def')
    if os.path.exists(final):
        parser.error(f'{final} exists; choose a new output directory')
    checkpoint = os.path.abspath(os.path.expanduser(args.checkpoint))
    circuit_dir = os.path.abspath(os.path.expanduser(args.circuit_dir))
    with open(args.config, encoding='utf-8') as stream:
        config = json.load(stream)
    config['result_dir'] = os.path.join(out, 'mixed')
    config_path = os.path.join(out, 'mixed.json')
    with open(config_path, 'w', encoding='utf-8') as stream:
        json.dump(config, stream, indent=2)
    trace_path = os.path.join(out, 'trace.jsonl')

    # DREAMPlace resolves its modules and thirdparty paths from its install directory.
    dreamplace_dir = os.path.abspath(os.path.expanduser(args.dreamplace_dir))
    sys.path.insert(0, os.path.join(dreamplace_dir, 'dreamplace'))
    sys.path.append(dreamplace_dir)
    os.chdir(dreamplace_dir)
    import NesterovAcceleratedGradientOptimizer as nesterov
    import Params
    import PlaceObj
    import Placer

    logging.root.name = 'DREAMPlace'
    logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                        format='[%(levelname)-7s] %(name)s - %(message)s')
    params = Params.Params()
    params.load(config_path)
    os.environ['OMP_NUM_THREADS'] = '%d' % params.num_threads

    device = torch.device('cuda' if params.gpu else 'cpu')
    model, _ = load_predictor(checkpoint, device)
    circuit = load_chipbench_circuit(circuit_dir)
    initial = parse_placement_state(params.def_input, circuit)
    objective = PPACoObjective(
        model, circuit, device=device, warmup_iters=args.warmup, total_iters=args.total,
        lambda_target=args.lam, eval_every=args.eval_every, placement_state=initial)
    x0, y0, x1, y1 = [float(value) for value in circuit['_norm_bbox']]
    names = list(circuit['_component_names'])
    macro_indices = torch.as_tensor(np.asarray(circuit['_macro_component_indices']),
                                    dtype=torch.long, device=device)
    state = dict(step=0, cache=None, tried=None, ratio=None, mapping=None,
                 movable_nodes=0, evaluations=0, seconds=0.0)
    trace = open(trace_path, 'w', encoding='utf-8')

    def to_normalized(pos_x, pos_y):
        m = state['mapping']
        center_x = (pos_x[m['ids']] + m['size_x'] / 2) / m['scale'] + m['shift_x']
        center_y = (pos_y[m['ids']] + m['size_y'] / 2) / m['scale'] + m['shift_y']
        return torch.stack([2 * (center_x - x0) / (x1 - x0) - 1,
                            2 * (center_y - y0) / (y1 - y0) - 1], dim=1)

    def build_mapping(placedb):
        """Map PPAPlace components to DREAMPlace nodes and check both coordinate systems agree."""
        name_to_id = placedb.node_name2id_map
        ids = np.array([name_to_id[name] if name in name_to_id else name_to_id[name.encode()]
                        for name in names], dtype=np.int64)
        node_ids = torch.as_tensor(ids, device=device)
        scale = float(params.scale_factor)
        state['mapping'] = dict(
            ids=node_ids, scale=scale,
            size_x=torch.as_tensor(np.asarray(placedb.node_size_x)[ids], dtype=torch.float32, device=device),
            size_y=torch.as_tensor(np.asarray(placedb.node_size_y)[ids], dtype=torch.float32, device=device),
            shift_x=float(params.shift_factor[0]), shift_y=float(params.shift_factor[1]),
            movable=node_ids < placedb.num_movable_nodes,
            # d(normalized centre) / d(DREAMPlace coordinate)
            chain_x=2.0 / ((x1 - x0) * scale), chain_y=2.0 / ((y1 - y0) * scale))
        state['movable_nodes'] = placedb.num_movable_nodes
        node_x = torch.as_tensor(np.asarray(placedb.node_x), dtype=torch.float32, device=device)
        node_y = torch.as_tensor(np.asarray(placedb.node_y), dtype=torch.float32, device=device)
        reference = torch.as_tensor(initial['component_positions'], dtype=torch.float32, device=device)
        mismatch = (to_normalized(node_x, node_y) - reference).abs().max().item()
        logging.info('CoOpt: %d components, %d movable, input coordinate mismatch %.3e'
                     % (len(names), int(state['mapping']['movable'].sum()), mismatch))
        if mismatch > 1e-4:
            raise RuntimeError('DREAMPlace and PPAPlace coordinates disagree on the input DEF')

    def to_dreamplace_gradient(gradient, like):
        m = state['mapping']
        result = torch.zeros_like(like).view(2, -1)
        keep = m['movable']
        result[0].index_add_(0, m['ids'][keep], (gradient[keep, 0] * m['chain_x']).to(like.dtype))
        result[1].index_add_(0, m['ids'][keep], (gradient[keep, 1] * m['chain_y']).to(like.dtype))
        return result.view(-1)

    def surrogate_term(placer_objective, pos):
        step = state['step']
        if state['mapping'] is None:
            build_mapping(placer_objective.placedb)
        weight = objective.get_lambda(step)
        if weight == 0:
            return None
        if state['tried'] != step:                      # one request per optimizer step
            state['tried'] = step
            started = time.time()
            with torch.no_grad():
                current = pos.detach().view(2, -1)
                components = to_normalized(current[0], current[1])
            value, gradient = objective.compute_ppa_loss(
                components[macro_indices], step, component_positions=components)
            if gradient is not None:
                term_gradient = to_dreamplace_gradient(gradient, pos.data)
                probe = pos.detach().clone().requires_grad_(True)
                wirelength_gradient, = torch.autograd.grad(
                    placer_objective.op_collections.wirelength_op(probe), probe)
                wirelength_l1 = wirelength_gradient.abs().sum().item()
                term_l1 = term_gradient.abs().sum().item()
                if args.weight_mode == 'relative' and state['ratio'] is None:
                    # |grad WL|_1 / |grad (WNS^ + TNS^)|_1, fixed from here on
                    state['ratio'] = wirelength_l1 / max(term_l1 / weight, 1e-30)
                multiplier = state['ratio'] if args.weight_mode == 'relative' else 1.0
                state['cache'] = (value * multiplier, term_gradient * multiplier)
                state['evaluations'] += 1
                record = dict(step=step, weight=weight, surrogate=value / weight,
                              multiplier=multiplier, wirelength_gradient_l1=wirelength_l1,
                              term_gradient_l1=term_l1 * multiplier,
                              term_over_wirelength=term_l1 * multiplier / max(wirelength_l1, 1e-30),
                              seconds=round(time.time() - started, 3))
                trace.write(json.dumps(record) + '\n')
                trace.flush()
                if state['evaluations'] <= 3 or state['evaluations'] % 10 == 0:
                    logging.info('CoOpt step=%d weight=%.5f surrogate=%.4f term/wirelength=%.3e'
                                 % (step, weight, record['surrogate'], record['term_over_wirelength']))
            state['seconds'] += time.time() - started
        return state['cache']

    def obj_and_grad_fn(self, pos):
        """PlaceObj.obj_and_grad_fn with the surrogate gradient added before preconditioning."""
        if pos.grad is not None:
            pos.grad.zero_()
        obj = self.obj_fn(pos)
        if obj.requires_grad:
            obj.backward()
        term = surrogate_term(self, pos)
        if term is not None and not args.control:
            pos.grad.data.add_(term[1])
            obj = obj + term[0]
        self.op_collections.precondition_op(pos.grad, self.density_weight,
                                            self.update_mask, self.fix_nodes_mask)
        return obj, pos.grad

    PlaceObj.PlaceObj.obj_and_grad_fn = obj_and_grad_fn
    optimizer_step = nesterov.NesterovAcceleratedGradientOptimizer.step

    def counted_step(self, closure=None):
        state['step'] += 1
        return optimizer_step(self, closure)

    nesterov.NesterovAcceleratedGradientOptimizer.step = counted_step

    started = time.time()
    Placer.place(params, params.__dict__.get('global_place_stages')[0].get('learning_rate'))
    summary = dict(summary=True, steps=state['step'], evaluations=state['evaluations'],
                   surrogate_seconds=round(state['seconds'], 1),
                   placement_seconds=round(time.time() - started, 1),
                   weight_mode=args.weight_mode, control=args.control, multiplier=state['ratio'])
    trace.write(json.dumps(summary) + '\n')
    trace.close()
    logging.info('CoOpt summary: %s' % json.dumps(summary))

    mixed_def = find_gp_def(config['result_dir'])
    if not mixed_def:
        raise SystemExit('DREAMPlace wrote no placement')
    result = legalize_dreamplace_output(
        mixed_def, load_chipbench_circuit(circuit_dir, use_reference=False), final)
    if not result.get('success'):
        raise SystemExit('macro legalization failed')
    print(f'Written: {final}')


if __name__ == '__main__':
    main()
