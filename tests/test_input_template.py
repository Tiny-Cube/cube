"""Keep the control template in sync with its parameters and source locations."""
import ast
from pathlib import Path
import re
import unittest

from wren.workflow.calculations import CALCULATIONS, EXTRACTION, FRAGMENT_EXTRACTION
from wren.workflow.control import ALLOWED


class InputTemplateTest(unittest.TestCase):
    def test_every_section_points_to_existing_source(self):
        root = Path(__file__).resolve().parents[1]
        lines = (root / 'input').read_text(encoding='utf-8').splitlines()
        for index, line in enumerate(lines):
            if line.startswith('$') and line != '$end':
                self.assertTrue(lines[index+1].startswith('# 源码：'), line)
            if not line.startswith('# 源码：'):
                continue
            refs = re.findall(r'(src/wren/[\w/]+\.(?:py|cu))(?:::(\w+))?', line)
            self.assertTrue(refs, line)
            for path, name in refs:
                source = root / path
                self.assertTrue(source.is_file(), path)
                if name:
                    module = ast.parse(source.read_text(encoding='utf-8'))
                    self.assertIn(name, [node.name for node in module.body if isinstance(node, ast.FunctionDef)], path)

    def test_gromacs_template_has_annotated_examples_for_all_applicable_fields(self):
        expected = {name: set(fields) for name, fields in ALLOWED.items()}
        expected[EXTRACTION] -= {'lammps-data', 'lammps-dump', 'lammps-units', 'lammps-timestep', 'element-map'}
        expected.update({name: {'do', *entry.modules} for name, entry in CALCULATIONS.items()})
        documented = {}
        section = None
        path = Path(__file__).resolve().parents[1] / 'input'
        for line_no, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
            line = line.strip()
            if line.startswith('$'):
                tag = line.split('#', 1)[0].strip()[1:]
                if tag == 'end':
                    self.assertIsNotNone(section, f'input:{line_no}')
                    section = None
                else:
                    self.assertIsNone(section, f'input:{line_no}')
                    section = EXTRACTION if tag == FRAGMENT_EXTRACTION else tag
                    self.assertNotIn(section, documented)
                    documented[section] = set()
                continue
            field = re.match(r'^#?\s*([a-z][\w-]*)\s*=', line)
            if field and section:
                # Optional settings use "# key = value  # explanation".
                _, _, explanation = line.lstrip('#').partition('#')
                self.assertTrue(explanation.strip(), f'input:{line_no} needs a field explanation')
                key = field.group(1)
                documented[section].add(EXTRACTION if key == FRAGMENT_EXTRACTION else key)
        self.assertIsNone(section, 'unterminated template section')
        self.assertEqual(set(documented), set(expected))
        for section, fields in expected.items():
            with self.subTest(section=section):
                self.assertEqual(documented[section], fields)
