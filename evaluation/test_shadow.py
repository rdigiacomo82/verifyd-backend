import unittest
import tempfile
from pathlib import Path
import numpy as np
from reportlab.pdfgen.canvas import Canvas
from onnx import helper as h, TensorProto as T
from media_shadow import pdf_signals, runtime, compare_logits


class TestShadow(unittest.TestCase):
    def test_layers(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)/"sample.pdf"
            c = Canvas(str(p))
            c.drawString(50,600,"Visible")
            c.showPage()
            line = c.beginText(50,600)
            line.setTextRenderMode(3)
            line.textLine("OCR")
            c.drawText(line)
            c.save()
            one = pdf_signals(p,1)
            both = pdf_signals(p)
            self.assertEqual(one["pages_checked"],1)
            self.assertEqual(one["painted"],7)
            self.assertEqual(both["invisible"],3)
            self.assertNotIn("OCR", str(both))

    def test_runtime(self):
        info = lambda name: h.make_tensor_value_info(name,T.FLOAT,[1,2])
        graph = h.make_graph([h.make_node("Neg",["x"],["y"])],"fixture",[info("x")],[info("y")])
        session = runtime(h.make_model(graph,ir_version=9,opset_imports=[h.make_opsetid("",17)]).SerializeToString())
        x = np.array([[1.,-2.]],dtype=np.float32)
        labels = {0:"fake",1:"real"}
        self.assertEqual(compare_logits(session,x,-x,labels)["max_error"],0)
        for ref,mapping in [(x,labels),(-x,{0:"0",1:"1"}),(x*np.nan,labels),(x[:,:1],labels)]:
            with self.assertRaises(ValueError):
                compare_logits(session,x,ref,mapping)
