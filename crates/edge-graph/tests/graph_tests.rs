// SPDX-License-Identifier: Apache-2.0
use edge_core::{DType, Error, Shape, Tensor};
use edge_graph::{Graph, NodeId, ValueId};
use edge_ops::{AttributeValue, Attributes, OperatorRegistry};

fn operators() -> OperatorRegistry {
    OperatorRegistry::with_builtins()
}

fn no_attributes() -> Attributes {
    Attributes::new()
}

#[test]
fn build_validate_and_inspect_a_multi_node_graph() {
    let mut graph = Graph::new("tiny_mlp");
    let x = graph
        .add_input("x", DType::F32, Shape::new([1, 4]).unwrap())
        .unwrap();
    let weights = graph
        .add_constant(
            "w",
            Tensor::from_f32(Shape::new([4, 3]).unwrap(), &[0.0; 12]).unwrap(),
        )
        .unwrap();
    let bias = graph
        .add_constant(
            "b",
            Tensor::from_f32(Shape::new([3]).unwrap(), &[0.0; 3]).unwrap(),
        )
        .unwrap();
    let hidden = graph
        .add_node_single(
            "MatMul",
            "matmul",
            &[x, weights],
            "hidden0",
            no_attributes(),
        )
        .unwrap();
    let biased = graph
        .add_node_single(
            "Add",
            "bias_add",
            &[hidden, bias],
            "biased",
            no_attributes(),
        )
        .unwrap();
    let relu = graph
        .add_node_single("ReLU", "relu", &[biased], "hidden", no_attributes())
        .unwrap();
    let mut softmax_attrs = Attributes::new();
    softmax_attrs.insert("axis".into(), AttributeValue::Int(1));
    let output = graph
        .add_node_single("Softmax", "softmax", &[relu], "probs", softmax_attrs)
        .unwrap();
    graph.mark_output(output).unwrap();

    assert!(!graph.is_resolved());
    assert!(matches!(graph.topological_order(), Err(Error::Graph(_))));
    let order = graph.validate(&operators()).unwrap();
    assert_eq!(order, vec![NodeId(0), NodeId(1), NodeId(2), NodeId(3)]);
    assert!(graph.is_resolved());
    assert_eq!(graph.topological_order().unwrap(), order);
    assert_eq!(graph.name(), "tiny_mlp");
    assert_eq!(graph.inputs(), &[x]);
    assert_eq!(graph.outputs(), &[output]);
    assert_eq!(graph.nodes().len(), 4);
    assert_eq!(graph.values().len(), 7);
    assert_eq!(graph.edges().len(), 6);
    assert_eq!(
        graph.edges()[0],
        edge_graph::Edge {
            from: x,
            to: NodeId(0),
            input_index: 0
        }
    );

    let hidden_value = graph.value(hidden).unwrap();
    assert_eq!(hidden_value.dtype(), Some(DType::F32));
    assert_eq!(hidden_value.shape(), Some(&Shape::new([1, 3]).unwrap()));
    assert!(matches!(
        hidden_value.kind(),
        edge_graph::ValueKind::Intermediate
    ));
    let probability = graph.value(output).unwrap();
    assert_eq!(probability.shape(), Some(&Shape::new([1, 3]).unwrap()));
    assert_eq!(probability.name(), "probs");
    assert_eq!(graph.value_by_name("w").unwrap().id(), weights);
    assert!(graph.value_by_name("w").unwrap().constant().is_some());
    assert_eq!(
        graph
            .value_by_name("w")
            .unwrap()
            .constant()
            .unwrap()
            .byte_len(),
        48
    );
    assert!(graph.value_by_name("missing").is_none());
    assert!(matches!(graph.value(ValueId(999)), Err(Error::Graph(_))));
    assert!(matches!(graph.node(NodeId(999)), Err(Error::Graph(_))));
    assert_eq!(graph.node(NodeId(2)).unwrap().name(), "relu");
    assert_eq!(graph.node(NodeId(2)).unwrap().op_type(), "ReLU");
    assert_eq!(
        graph.node(NodeId(3)).unwrap().int_attribute("axis"),
        Some(1)
    );
    assert_eq!(graph.node(NodeId(2)).unwrap().int_attribute("axis"), None);
    assert_eq!(graph.node(NodeId(0)).unwrap().inputs(), &[x, weights]);
    assert_eq!(graph.node(NodeId(0)).unwrap().outputs(), &[hidden]);
    assert_eq!(graph.node(NodeId(3)).unwrap().attributes().len(), 1);
    assert_eq!(graph.value_ids_by_name().len(), graph.values().len());

    // Any mutation after validation requires a fresh validation pass.
    let next = graph
        .add_node_single("Sigmoid", "sigmoid", &[output], "squashed", no_attributes())
        .unwrap();
    graph.mark_output(output).unwrap_err();
    graph.mark_output(next).unwrap();
    assert!(!graph.is_resolved());
    let second_order = graph.validate(&operators()).unwrap();
    assert_eq!(second_order.last(), Some(&NodeId(4)));
}

#[test]
fn validation_reports_operator_input_and_attribute_errors() {
    let mut unknown_op = Graph::new("unknown_op");
    let x = unknown_op
        .add_input("x", DType::F32, Shape::new([1]).unwrap())
        .unwrap();
    let y = unknown_op
        .add_node_single("Abs", "abs", &[x], "y", no_attributes())
        .unwrap();
    unknown_op.mark_output(y).unwrap();
    let error = unknown_op.validate(&operators()).unwrap_err();
    assert!(matches!(error, Error::Graph(_)));
    assert!(error.to_string().contains("unsupported operator 'Abs'"));
    assert!(unknown_op.value(y).unwrap().dtype().is_none());
    assert!(!unknown_op.is_resolved());

    let mut missing_input = Graph::new("missing_input");
    let y = missing_input
        .add_node_single("ReLU", "relu", &[ValueId(77)], "y", no_attributes())
        .unwrap();
    missing_input.mark_output(y).unwrap();
    let error = missing_input.validate(&operators()).unwrap_err();
    assert!(error.to_string().contains("unknown value 77"));

    let mut bad_attribute = Graph::new("bad_attribute");
    let x = bad_attribute
        .add_input("x", DType::F32, Shape::new([2, 3]).unwrap())
        .unwrap();
    let mut attributes = Attributes::new();
    attributes.insert("axis".into(), AttributeValue::Int(5));
    let y = bad_attribute
        .add_node_single("Softmax", "softmax", &[x], "y", attributes)
        .unwrap();
    bad_attribute.mark_output(y).unwrap();
    let error = bad_attribute.validate(&operators()).unwrap_err();
    assert!(error.to_string().contains("axis 5 is out of range"));
    assert!(bad_attribute.value(y).unwrap().dtype().is_none());

    let mut incompatible = Graph::new("incompatible");
    let x = incompatible
        .add_input("x", DType::F32, Shape::new([2, 3]).unwrap())
        .unwrap();
    let w = incompatible
        .add_constant(
            "w",
            Tensor::from_f32(Shape::new([2, 3]).unwrap(), &[0.0; 6]).unwrap(),
        )
        .unwrap();
    let y = incompatible
        .add_node_single("MatMul", "matmul", &[x, w], "y", no_attributes())
        .unwrap();
    incompatible.mark_output(y).unwrap();
    let error = incompatible.validate(&operators()).unwrap_err();
    assert!(error.to_string().contains("inner dimensions differ"));

    let mut wrong_output_count = Graph::new("wrong_output_count");
    let x = wrong_output_count
        .add_input("x", DType::F32, Shape::new([1]).unwrap())
        .unwrap();
    let outputs = wrong_output_count
        .add_node("ReLU", "relu", &[x], &["y1", "y2"], no_attributes())
        .unwrap();
    wrong_output_count.mark_output(outputs[0]).unwrap();
    let error = wrong_output_count.validate(&operators()).unwrap_err();
    assert!(error.to_string().contains("declares 2 outputs"));
}

#[test]
fn validation_detects_cycles_and_dangling_or_missing_outputs() {
    let mut self_cycle = Graph::new("self_cycle");
    let future = ValueId(self_cycle.values().len());
    let y = self_cycle
        .add_node_single("ReLU", "self_loop", &[future], "y", no_attributes())
        .unwrap();
    assert_eq!(y, future);
    self_cycle.mark_output(y).unwrap();
    let error = self_cycle.validate(&operators()).unwrap_err();
    assert!(error.to_string().contains("cycle"));
    assert!(!self_cycle.is_resolved());

    let mut no_output = Graph::new("no_output");
    no_output
        .add_input("x", DType::F32, Shape::new([1]).unwrap())
        .unwrap();
    assert!(matches!(
        no_output.validate(&operators()),
        Err(Error::Graph(_))
    ));

    let mut unknown_output = Graph::new("unknown_output");
    assert!(matches!(
        unknown_output.mark_output(ValueId(5)),
        Err(Error::Graph(_))
    ));

    let mut duplicate_node = Graph::new("duplicate_node");
    let x = duplicate_node
        .add_input("x", DType::F32, Shape::new([1]).unwrap())
        .unwrap();
    let y1 = duplicate_node
        .add_node_single("ReLU", "same", &[x], "y1", no_attributes())
        .unwrap();
    let error = duplicate_node
        .add_node_single("ReLU", "same", &[x], "y2", no_attributes())
        .unwrap_err();
    assert!(error.to_string().contains("duplicate node name"));
    duplicate_node.mark_output(y1).unwrap();
    assert!(duplicate_node.validate(&operators()).is_ok());
}

#[test]
fn input_and_node_names_are_checked_before_mutation() {
    let mut graph = Graph::new("names");
    let x = graph
        .add_input("x", DType::F32, Shape::new([1]).unwrap())
        .unwrap();
    assert!(matches!(
        graph.add_input("x", DType::F32, Shape::new([1]).unwrap()),
        Err(Error::Graph(_))
    ));
    assert!(matches!(
        graph.add_input("", DType::F32, Shape::new([1]).unwrap()),
        Err(Error::Graph(_))
    ));
    assert!(matches!(
        graph.add_node("ReLU", "n", &[x], &["x"], no_attributes()),
        Err(Error::Graph(_))
    ));
    assert!(matches!(
        graph.add_node("ReLU", "n", &[x], &["y", "y"], no_attributes()),
        Err(Error::Graph(_))
    ));
    assert!(matches!(
        graph.add_node("", "n", &[x], &["y"], no_attributes()),
        Err(Error::Graph(_))
    ));
    assert!(matches!(
        graph.add_node("ReLU", "", &[x], &["y"], no_attributes()),
        Err(Error::Graph(_))
    ));
    assert!(matches!(
        graph.add_node("ReLU", "n", &[x], &[], no_attributes()),
        Err(Error::Graph(_))
    ));
    assert!(matches!(
        graph.add_node("ReLU", "n", &[x], &[""], no_attributes()),
        Err(Error::Graph(_))
    ));
    assert_eq!(graph.nodes().len(), 0);
    assert_eq!(graph.values().len(), 1);
    assert_eq!(
        graph
            .add_constant("c", Tensor::from_u8(Shape::scalar(), &[1]).unwrap())
            .unwrap(),
        ValueId(1)
    );
    assert!(matches!(
        graph.add_constant("c", Tensor::from_u8(Shape::scalar(), &[2]).unwrap()),
        Err(Error::Graph(_))
    ));
}

#[test]
fn graphs_with_direct_input_or_constant_outputs_validate() {
    let mut passthrough = Graph::new("passthrough");
    let x = passthrough
        .add_input("x", DType::I64, Shape::new([0, 2]).unwrap())
        .unwrap();
    passthrough.mark_output(x).unwrap();
    assert_eq!(
        passthrough.validate(&operators()).unwrap(),
        Vec::<NodeId>::new()
    );
    assert_eq!(
        passthrough.value(x).unwrap().shape(),
        Some(&Shape::new([0, 2]).unwrap())
    );
    assert!(passthrough.edges().is_empty());

    let mut constant_only = Graph::new("constant_only");
    let c = constant_only
        .add_constant("answer", Tensor::from_i32(Shape::scalar(), &[42]).unwrap())
        .unwrap();
    constant_only.mark_output(c).unwrap();
    assert!(constant_only.validate(&operators()).unwrap().is_empty());
    assert_eq!(constant_only.outputs(), &[c]);
}
