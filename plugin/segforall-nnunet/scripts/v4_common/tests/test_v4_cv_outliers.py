from v4_common.cv_outliers import cross, cv_outliers


def _rows():
    rows = [{"caso": f"X_{i:04d}", "estrutura": "a", "dice": 0.95 + (i % 3) * 0.005} for i in range(1, 21)]
    rows[4]["dice"] = 0.0  # X_0005 muito abaixo
    rows += [{"caso": f"X_{i:04d}", "estrutura": "b", "dice": 0.5 + (i % 3) * 0.01} for i in range(1, 21)]  # estrutura dificil, todas iguais
    return rows


def test_flags_only_drop_below_structure_median():
    assert cv_outliers(_rows()) == {"5": ["a"]}


def test_cross_matches_ids_by_number_and_reports_missing_signal():
    cv = cv_outliers(_rows())
    insp = {"findings": [{"code": "volume_atipico", "ids": ["P005", "P009"]}, {"code": "duplicados", "ids": ["P001"]}]}
    got = {r["caso"]: r["veredito"] for r in cross(cv, insp)}
    assert got == {"P005": "sinal nos dois", "P009": "sem sinal na CV"}
    insp2 = {"findings": [{"code": "volume_atipico", "ids": ["P009", "P999"]}]}
    assert {r["caso"]: r["veredito"] for r in cross(cv, insp2, {str(i) for i in range(1, 21)})} == {"P009": "sem sinal na CV", "P999": "fora da CV", "5": "so na CV"}
    assert [r["veredito"] for r in cross(cv, {"findings": []})] == ["so na CV"]


def test_count_error_uses_absolute_value_and_min_drop():
    rows = [{"caso": f"X_{i}", "erro_contagem": 0} for i in range(30)] + [{"caso": "X_90", "erro_contagem": -5}, {"caso": "X_91", "erro_contagem": 1}]
    assert cv_outliers(rows, "erro_contagem", min_drop=3, absolute=True) == {"90": ["caso"]}


def test_warns_when_metric_is_too_spread_to_flag_anything():
    rows = [{"caso": f"X_{i}", "dice": v} for i, v in enumerate([0.0, 0.1, 0.2, 0.25, 0.3, 0.35, 0.4, 0.6])]
    useless = []
    assert cv_outliers(rows, useless=useless) == {} and useless == ["caso"]


def test_abs_nunca_e_inutil():
    # sem teto nem piso: o erro de contagem sempre pode passar do limite, entao nao ha o que avisar
    rows = [{"caso": str(i), "erro_contagem": v} for i, v in enumerate([0, 0, 1, -1, 0, 9, 0, 1])]
    useless = []
    out = cv_outliers(rows, "erro_contagem", min_drop=3, absolute=True, useless=useless)
    assert useless == [] and out == {"5": ["caso"]}
