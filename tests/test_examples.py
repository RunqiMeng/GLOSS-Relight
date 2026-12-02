"""CPU-only command contract tests for the example runner."""
import unittest
import run_example as r


class ExampleTests(unittest.TestCase):
    def cmd(self,*args):
        return r.command(r.parser().parse_args(list(args)))[1]

    def test_all_examples(self):
        for c in r.cases():
            with self.subTest(c=c["key"]):
                t=self.cmd("--case",c["key"],"--mode","text")
                self.assertNotIn("--reference-image",t)
                self.assertIn(c["default_template"],t)
                v=self.cmd("--case",c["case_id"],"--mode","reference")
                self.assertIn("--reference-image",v)
                self.assertNotIn("--prompt",v)
                self.assertNotIn("--template",v)
                self.assertIn("--save-gbuffer",v)

    def test_custom_text(self):
        t=self.cmd("--case","beach","--mode","text","--prompt","Warm lighting from the left.")
        self.assertNotIn("--template",t)
        self.assertIn("Warm lighting from the left.",t)

    def test_custom_template(self):
        t=self.cmd("--case","garage","--template","left_golden_hour","--postprocess")
        self.assertIn("left_golden_hour",t)
        self.assertIn("--postprocess",t)
        self.assertNotIn("--prompt",t)

    def test_reference_rejects_text(self):
        with self.assertRaises(ValueError):
            self.cmd("--case","beach","--mode","reference","--prompt","blue hour")

    def test_frame_limit(self):
        with self.assertRaises(ValueError):self.cmd("--case","dog","--frames","82")


if __name__=="__main__":unittest.main()
