import registryRaw from './generated/registry.json';

export interface RegistryLevel {
  id: string;
  label: string;
  status: 'active' | 'planned';
  tasks: number;
  url: string;
}

export interface RegistryTrack {
  id: string;
  language: string;
  language_name: string;
  instruction_language: string;
  instruction_language_name: string;
  library_code: string | null;
  total_tasks: number;
  url: string;
  levels: RegistryLevel[];
}

export interface RegistryCourse {
  course_id: string;
  name: string;
  framework_id: string;
  description: string;
  category: 'framework' | 'focused';
  track_axis: 'explicit' | 'implicit';
  level_axis: 'explicit' | 'implicit';
  total_tasks: number;
  total_lessons: number;
  url: string;
  github_url: string;
  tracks: RegistryTrack[];
}

export interface RegistryLibrary {
  code: string;
  name: string;
  version: string;
  description: string;
  counts: {
    skill_groups: number;
    skill_concepts: number;
    expressions: number;
    lexicon: number;
  };
  used_by: { label: string; url: string; tasks: number }[];
  url: string;
  github_url: string;
}

interface Registry {
  courses: RegistryCourse[];
  libraries: RegistryLibrary[];
}

const registry = registryRaw as Registry;

export const courses = registry.courses;
export const libraries = registry.libraries;
export const frameworkCourses = courses.filter((c) => c.category === 'framework');
export const focusedCourses = courses.filter((c) => c.category === 'focused');
