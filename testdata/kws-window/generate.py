"""Build tiny scripted ONNX models exercising the actual native KWS decoder.

This is an algorithm regression fixture, not an acoustic/real-speech test.
Encoder state carries a frame counter; the joiner supplies known probabilities.
"""
from pathlib import Path
import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh, TensorProto as T

import argparse
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('template', type=Path, help='zipformer2 chunk-16 encoder ONNX; only metadata and IO shapes are read')
args = parser.parse_args()
template = onnx.load(args.template)
out = Path(__file__).resolve().parent
out.mkdir(exist_ok=True)

def tensor(name, value, dtype=np.int64):
    return nh.from_array(np.array(value, dtype=dtype), name)

def save(name, nodes, inputs, outputs, initializers, metadata):
    graph = h.make_graph(nodes, name, inputs, outputs, initializers)
    model = h.make_model(graph, opset_imports=[h.make_opsetid('', 13)], ir_version=8)
    h.set_model_props(model, metadata)
    onnx.checker.check_model(model)
    onnx.save(model, out / (name + '.onnx'))

nodes = [h.make_node('Identity', [i.name], [o.name]) for i,o in zip(template.graph.input[1:-1], template.graph.output[1:-1])]
nodes += [h.make_node('Unsqueeze', ['processed_lens','axis1'], ['counter']),
          h.make_node('Add', ['counter','range8'], ['frames']),
          h.make_node('Cast', ['frames'], ['float_frames'], to=T.FLOAT),
          h.make_node('Unsqueeze', ['float_frames','axis2'], ['encoder_out']),
          h.make_node('Add', ['processed_lens','eight'], ['new_processed_lens'])]
outputs = [h.make_tensor_value_info('encoder_out', T.FLOAT, ['N',8,1]), *template.graph.output[1:]]
save('encoder', nodes, list(template.graph.input), outputs,
     [tensor('axis1',[1]),tensor('axis2',[2]),tensor('range8',list(range(8))),tensor('eight',8)],
     {x.key:x.value for x in template.metadata_props})

save('decoder', [h.make_node('ReduceSum',['y','axis1'],['sum'],keepdims=1),
                 h.make_node('Cast',['sum'],['float_sum'],to=T.FLOAT),
                 h.make_node('Mul',['float_sum','zero'],['decoder_out'])],
     [h.make_tensor_value_info('y',T.INT64,['N',2])],
     [h.make_tensor_value_info('decoder_out',T.FLOAT,['N',1])],
     [tensor('axis1',[1]),tensor('zero',0,np.float32)],{'context_size':'2','vocab_size':'9'})

for name, probabilities in [('miss',[.44]+[.85]*7),('false_accept',[.99]+[.85]*6+[.44])]:
    logits = np.full((256,9), np.log(.001/8), dtype=np.float32)
    logits[:,0] = np.log(.999)
    sequence = [(7,.99), *zip([1,1,2,3,4,5,1,6], probabilities)]
    for frame,(token,p) in enumerate(sequence):
        logits[frame,:] = np.log((1-p)/8)
        logits[frame,token] = np.log(p)
    save('joiner_'+name, [h.make_node('Cast',['encoder_out'],['frame_int'],to=T.INT64),
                          h.make_node('Squeeze',['frame_int','axis1'],['frame']),
                          h.make_node('Gather',['table','frame'],['logit'],axis=0)],
         [h.make_tensor_value_info('encoder_out',T.FLOAT,['N',1]),h.make_tensor_value_info('decoder_out',T.FLOAT,['N',1])],
         [h.make_tensor_value_info('logit',T.FLOAT,['N',9])],
         [tensor('axis1',[1]),nh.from_array(logits,'table')],{'joiner_dim':'1'})
(out/'tokens.txt').write_text('<blk> 0\nx 1\niao 2\nai 3\nt 4\nong 5\nue 6\nn 7\n<unk> 8\n',encoding='utf-8')
(out/'keywords.txt').write_text('x iao ai t ong x ue #0.8 @wake\n',encoding='utf-8')
print(out)
