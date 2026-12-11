"""Harmonize 75 and 80 undergrad frames to a common English vocabulary -> data/h80.parquet, h75.parquet, tiers_h.json"""
import pandas as pd, numpy as np, json, unicodedata
D = "/home/claude/paper2/data"

def strip_acc(s):
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn") if isinstance(s, str) else s

SECTOR = {'Acero/otros metales': 'Steel/other metals', 'Agricultura/Ganadería/Forestal/Pesca': 'Agriculture/Livestock/Forestry/Fishing',
 'Alimentos/Bebidas/Tabaco': 'Food/Beverage/Tobacco', 'Automotriz/Autopartes': 'Automotive/Auto Parts', 'Cemento/vidrio/otros minerales': 'Cement/glass/other minerals',
 'Comercio': 'Trade', 'Construcción': 'Building', 'Consultoras/agencias y similares': 'Consultants/agencies', 'Consultants/agencies and similars': 'Consultants/agencies',
 'Consultants/agencies and the like': 'Consultants/agencies', 'Electricidad/agua/gas': 'Electricity/water/gas', 'Hoteles/Restaurantes': 'Hotels/Restaurants',
 'Industria Química': 'Chemical industry', 'Maquinaria/equipo/aparatos eléctricos': 'Electrical machinery/equipment/apparatus', 'Minería': 'Mining', 'Otros': 'Other', 'Others': 'Other',
 'Servicios Educativos': 'Educational services', 'Servicios Financieros/Seguros': 'Financial Services/Insurance', 'Servicios de Salud': 'Health services',
 'Textil/Cuero': 'Textile/Leather', 'Transporte': 'Transportation', 'Gobierno': 'Goverment'}
POS = {'Analista/Asistente': 'Analyst/Assistant', 'Otro': 'Other', 'Coordinador/Supervisor': 'Coordinator/Supervisor', 'Ejecutivo': 'Executive',
 'Jefe de Departamento/Jefe de Área': 'Head of Department/Head of Area', 'Consultor': 'Consultant', 'Gerente': 'Manager', 'Profesionista Independiente': 'Independent Professional',
 'Propietario': 'Owner', 'Vendedor': 'Seller', 'Profesor/Investigador': 'Research professor', 'Director de Departamento': 'Department Director',
 'Director General': 'CEO / Managing Director', 'Director General/CEO': 'CEO / Managing Director'}
SIZE = {'2,500 or more employees': '>100', 'From 1,000 to 2,499 employees': '>100', 'From 500 to 999 employees': '>100', 'More than 100 employees': '>100',
 'Más de 100 empleados': '>100', 'From 51 to 100 employees': '51-100', 'De 51 a 100 empleados': '51-100', 'From 11 to 50 employees': '11-50', 'De 11 a 50 empleados': '11-50',
 'From 1 to 10 employees': '1-10', 'De 1 a 10 empleados': '1-10', 'Self employment': 'self', 'Autoempleo': 'self'}
EDU = {'Universidad': 'University', 'Posgrado': 'Postgraduate', 'Preparatoria': 'High School', 'Carrera Técnica': 'Technical Career', 'Primaria': 'Primary level',
 'Secundaria': 'Secondary level', 'No aplica': 'Not applicable', 'Sin estudios': 'Without studies'}
OCC = {'Socio o dueño de una empresa': 'Partner or owner of a company', 'Socia o dueña de una empresa': 'Partner or owner of a company', 'Empleado de una empresa': 'Employee of a company',
 'Empleada de una empresa': 'Employee of a company', 'Directivo de una empresa': 'Manager of a company', 'Directiva de una empresa': 'Manager of a company',
 'Profesionista independiente': 'Freelancer', 'Servidor Público (federal, estatal o municipal)': 'Public Servant', 'Servidora pública (federal, estatal o municipal)': 'Public Servant',
 'Public Servant (federal, state or municipal)': 'Public Servant', 'Comerciante': 'Trader', 'Otro, Â¿cuál?': 'Other', 'Otro, ¿cuál?': 'Other', 'Other, which one?': 'Other',
 'Técnico o que desarrolla un oficio (por ejemplo, plomero)': 'Technician', 'Technician or tradesman (for example, plumber)': 'Technician', 'Obrero de una empresa': 'Worker of a company',
 'Obrera de una empresa': 'Worker of a company', 'Ama de casa': 'Housework'}
SCHOOL = {'Arquitectura y Diseño': 'Arquitectura, Arte y Diseño', 'Gobierno y Ciencias Sociales': 'Ciencias Sociales y Gobierno', 'SD': None}
YN = {'Sí': 'Yes', 'Si': 'Yes', 'No': 'No', 'Yes': 'Yes', 'Curso actualmente': 'Currently studying', 'I am currently studying a graduate program': 'Currently studying'}
PG = {'Doctorado': 'Doctorate', 'Especialidad': 'Specialty', 'Maestría': "Master's Degree", 'Residencia/Especialidad Medica': 'Residency / Medical Specialty'}
MX_STATES = set(map(strip_acc, ['Aguascalientes','Baja California','Baja California Sur','Campeche','Chiapas','Chihuahua','Ciudad de México','Coahuila','Colima','Durango','Estado de México','Guanajuato','Guerrero','Hidalgo','Jalisco','Michoacán','Morelos','Nayarit','Nuevo León','Oaxaca','Puebla','Querétaro','Quintana Roo','San Luis Potosí','Sinaloa','Sonora','Tabasco','Tamaulipas','Tlaxcala','Veracruz','Yucatán','Zacatecas','Distrito Federal']))

def harmonize(f, survey):
    h = pd.DataFrame(index=f.index)
    h["ResponseId"] = f.ResponseId; h["survey"] = survey; h["survey_year"] = f.survey_year
    h["Gender"] = f.Gender.map({'M': 'M', 'F': 'F', 'Hombre': 'M', 'Mujer': 'F'})
    h["Campus"] = f.Campus.str.replace("ITESM Campus ", "", regex=False).map(strip_acc)
    h["Program"] = f.Program.map(strip_acc); h["School"] = f.School.replace(SCHOOL)
    h["Graduation_Year"] = f.Graduation_Year; h["Age"] = f.Age
    h["Age_at_grad"] = f.Age - (f.survey_year - f.Graduation_Year)
    h["Mexican"] = f.Nationality.isin(["Mexican", "Mexicana"]).astype(float); h.loc[f.Nationality.isna(), "Mexican"] = np.nan
    if survey == "80":
        st = f.State_Before_Studies.map(strip_acc); st = st.where(f.Country_Before_Studies.isin(["México", "Mexico"]), "ABROAD")
    else:
        st = f.Place_Before_Studies.map(strip_acc); st = st.where(st.isin(MX_STATES), "ABROAD").where(f.Place_Before_Studies.notna(), None)
    h["State_Before"] = st
    h["Father_Education"] = f.Father_Education.replace(EDU); h["Mother_Education"] = f.Mother_Education.replace(EDU)
    h["Father_Occ"] = f.Father_Occupation_At_Enrollment.replace(OCC); h["Mother_Occ"] = f.Mother_Occupation_At_Enrollment.replace(OCC)
    h["Scholarship"] = f.Scholarship.map(YN); h["Scholarship_Pct"] = f.Scholarship_Pct
    h["FJ_position"] = f.FJ_position.replace(POS); h["FJ_sector"] = f.FJ_sector.replace(SECTOR); h["FJ_size"] = f.FJ_size.map(SIZE)
    h["FJ_start_year"] = f.FJ_start_year; h["FJ_years_after_grad"] = f.FJ_years_after_grad
    h["FJ_log_salary"] = f.FJ_log_salary
    h["FJ_abroad"] = (~f.FJ_country.isin(["MEXICO", "México", "MÉXICO", "Mexico", "MÉXICO ", "MEXICO "]) & f.FJ_country.notna()).astype(float); h.loc[f.FJ_country.isna(), "FJ_abroad"] = np.nan
    h["Postgrad"] = f.Postgrad.map(YN); h["Postgrad_level1"] = f.Postgrad_level1.replace(PG); h["Worked_abroad"] = f.Worked_abroad.map(YN)
    for c in [c for c in f.columns if c.startswith("y_")] + ["yes23", "first_found_year", "years_to_found", "n_companies", "n_active"]:
        h[c] = f[c]
    h["c1_sector"] = f.c1_sector.replace(SECTOR); h["c1_found_year"] = f.c1_found_year; h["c1_age_at_found"] = f.c1_age_at_found
    h["c1_years_since_found"] = f.c1_years_since_found; h["Incubated"] = f.Q26.map(YN) if "Q26" in f else None
    return h

a = pd.read_parquet(f"{D}/f80.parquet"); a = a[a.level == "Profesional"]
b = pd.read_parquet(f"{D}/f75.parquet"); b = b[b.level == "Profesional"]
h80 = harmonize(a, "80"); h75 = harmonize(b, "75")
# salary deflation: 75 salaries are already "actualizados" (updated) in the 75 file; 80 nominal. Rank-normalize within survey to be safe.
for h in (h80, h75):
    h["FJ_salary_pct"] = h.FJ_log_salary.rank(pct=True)
T0 = ["Gender", "Campus", "Program", "School", "Graduation_Year", "Age", "Mexican", "State_Before", "Father_Education", "Mother_Education", "Father_Occ", "Mother_Occ", "Scholarship", "Scholarship_Pct"]
T3 = ["FJ_position", "FJ_sector", "FJ_size", "FJ_start_year", "FJ_years_after_grad", "FJ_salary_pct", "FJ_abroad", "Postgrad", "Postgrad_level1", "Worked_abroad"]
T3_strict = ["FJ_sector", "FJ_size", "FJ_start_year", "FJ_years_after_grad", "FJ_salary_pct", "FJ_abroad"]  # first-job only, position removed (Owner), no postgrad/abroad (timing unknown)
F = ["c1_sector", "c1_found_year", "c1_age_at_found", "c1_years_since_found"]
json.dump({"T0": T0, "T3": T3, "T3_strict": T3_strict, "F": F}, open(f"{D}/tiers_h.json", "w"), indent=1)
h80.to_parquet(f"{D}/h80.parquet"); h75.to_parquet(f"{D}/h75.parquet")
for name, h in [("80", h80), ("75", h75)]:
    print(name, h.shape); print(h[T0 + T3].isna().mean().round(3).to_dict())
    print(h.FJ_size.value_counts(dropna=False).to_dict()); print(h.State_Before.value_counts().head(4).to_dict())
