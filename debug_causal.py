import sys, traceback
sys.path.insert(0, '.')
import pandas as pd
from backend.preprocessing import preprocess_data
from dowhy import CausalModel

df = pd.read_csv('dataset/HR-Employee-Attrition.csv')
df_proc, _, _, _ = preprocess_data(df)

treatment = 'OverTime'
outcome = 'Attrition'
common = ['Age', 'JobLevel', 'YearsAtCompany']

all_nodes = [treatment, outcome] + [c for c in common if c not in (treatment, outcome)]
node_index = {n: i for i, n in enumerate(all_nodes)}

gml_lines = ['graph [', '  directed 1']
for n in all_nodes:
    gml_lines.append(f'  node [ id {node_index[n]} label "{n}" ]')
gml_lines.append(f'  edge [ source {node_index[treatment]} target {node_index[outcome]} ]')
for c in common:
    gml_lines.append(f'  edge [ source {node_index[c]} target {node_index[treatment]} ]')
    gml_lines.append(f'  edge [ source {node_index[c]} target {node_index[outcome]} ]')
gml_lines.append(']')
gml_string = '\n'.join(gml_lines)
print('GML String:')
print(gml_string)
print()

try:
    model = CausalModel(data=df_proc, treatment=treatment, outcome=outcome, graph=gml_string)
    ident = model.identify_effect(proceed_when_unidentifiable=True)
    est = model.estimate_effect(ident, method_name='backdoor.linear_regression', target_units='ate')
    print('ATE:', est.value)
except Exception as e:
    traceback.print_exc()
