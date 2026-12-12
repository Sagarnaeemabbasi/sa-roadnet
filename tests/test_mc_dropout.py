import torch

from sa_roadnet.perception.mc_dropout import add_mc_dropout, mc_dropout_layers, set_mc_mode


def test_dropout_inserted_in_forward_path_and_stochastic():
    from ultralytics.nn.tasks import DetectionModel

    m = DetectionModel("yolov8n.yaml", nc=4, verbose=False).eval()
    assert add_mc_dropout(m, p=0.3) == 3          # one per detection scale
    assert add_mc_dropout(m, p=0.3) == 3          # idempotent
    layer = mc_dropout_layers(m)[0]
    outs = []
    layer.register_forward_hook(lambda mod, i, o: outs.append((i[0].clone(), o.clone())))
    x = torch.rand(1, 3, 320, 320)
    with torch.no_grad():
        set_mc_mode(m, False)
        m(x)
        set_mc_mode(m, True)
        m(x)
        m(x)
    (i0, o0), (_, o1), (_, o2) = outs
    assert torch.equal(i0, o0)                    # eval: identity
    assert not torch.equal(o1, o2)                # MC mode: different masks each pass
    assert not m.training                         # rest of the network stays in eval
