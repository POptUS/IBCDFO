% ----- HARDCODED VALUES
[HERE_PATH, ~, ~] = fileparts(mfilename('fullpath'));
CLONE_ROOT = char(java.io.File(fullfile(HERE_PATH, '..')).getCanonicalPath());
GOOMBAH_M_PATH = fullfile(CLONE_ROOT, "goombah", "m");

BENDFO_ENV_VAR = 'BENDFO_PATH';

% ----- SEARCH FOR BenDFO DEPENDENCE
bendfo_default = fullfile(CLONE_ROOT, '..', 'BenDFO');
bendfo_value = getenv(BENDFO_ENV_VAR);
if exist(bendfo_default, 'dir')
    bendfo_path = bendfo_default;
elseif ~isempty(bendfo_value)
    bendfo_path = bendfo_value;
else
    msg = "IBCDFO tests use BenDFO: https://github.com/POptUS/BenDFO.  ";
    msg = msg + "Either clone that repo next to your IBCDFO repo, or set the ";
    msg = msg + BENDFO_ENV_VAR + " env var to the location of your clone.";
    error(msg);
end
disp(" ");
disp(['Using BenDFO at', bendfo_path]);
disp(" ");

bendfo_m_path    = fullfile(bendfo_path, 'm');
bendfo_data_path = fullfile(bendfo_path, 'data');
if ~exist(bendfo_m_path, 'dir') || ~exist(bendfo_data_path, 'dir')
    error('The BenDFO clone is missing the m or data folders.');
end

% ----- ADD DEPENDENCIES TO PATH
old_path = addpath(bendfo_m_path);
addpath(bendfo_data_path);

% ----- RUN TESTS FOR ALL MATLAB SUBPACKAGES IN IBCDFO
old_cwd = cd(CLONE_ROOT);

% Automatically discover all MATLAB subpackages in a deterministic order.
subpackages = dir(fullfile(CLONE_ROOT, '**', 'm*'));
subpackages = subpackages([subpackages.isdir] & strcmp({subpackages.name}, "m"));
subpackages = sort(string(fullfile({subpackages.folder}, {subpackages.name})));
disp(sprintf("\nTesting in MATLAB subpackages"));
for each = subpackages
    disp(sprintf("\t%s", each));
end

% Automatically discover all *.m files we could test in the repository.
m_files = dir(fullfile(CLONE_ROOT, '**', '*.m'));
m_files = m_files(~[m_files.isdir]);
m_files = string(fullfile({m_files.folder}, {m_files.name}));

% These can only be tested when GAMS is available, which is generally not the
% case.
base = fullfile(GOOMBAH_M_PATH, "subproblems");
files = ["save_quadratics_call_GAMS.m", ...
         "save_censored_L1_loss_data.m", ...
         "save_piecewise_quadratic_data.m", ...
         "solve_matts_LP.m", ...
         "solve_matts_QCP.m"];
to_exclude = fullfile(base, files);
% Users test GAMS functionality using these manual test scripts.
base = fullfile(GOOMBAH_M_PATH, "tests", "manual_gams");
files = ["manual_goombah_gams_check.m", ...
         "manual_goombah_GAMS_vs_pounders.m"];
to_exclude = union(to_exclude, fullfile(base, files));
% TODO: Jeff to comment on these...
base = fullfile(GOOMBAH_M_PATH, "tests", "mpc_tests");
files = ["call_many_manifold_sampling_methods_on_many_hfuns.m", ...
         "process_manifold_sampling_runs_alt.m"];
to_exclude = union(to_exclude, fullfile(base, files));

base = fullfile(GOOMBAH_M_PATH, "tests", "mpc_tests", "test_problems");
files = ["blackbox.m", "jacobian.m"];
to_exclude = union(to_exclude, fullfile(base, files));
% Including this script causes issues.
to_exclude = union(to_exclude, sprintf("%s.m", mfilename('fullpath')));

% Exclude files that we cannot or should not test
assert(all(to_exclude == intersect(to_exclude, m_files)));
m_files = setdiff(m_files, to_exclude);

xml_report = strtrim(getenv("M_COV_XML_FILE"));
html_report = strtrim(getenv("M_COV_HTML_FILE"));
[result, report] = runtests(subpackages, "IncludeSubfolders", true, "ReportCoverageFor", m_files);
if strlength(xml_report) > 0
    disp(sprintf("Generating XML-format report %s", xml_report));
    generateCoberturaReport(report, xml_report);
end
if strlength(html_report) > 0
    disp(sprintf("Generating HTML-format report %s", html_report));
    generateHTMLReport(report, html_report);
end
assertSuccess(result);

cd(old_cwd);

% ----- RESTORE TO INCOMING MATLAB SETUP
path(old_path);
